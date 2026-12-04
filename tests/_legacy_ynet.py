# Verbatim copy of the original research implementation (Downscaling_Ynet/ynet.py), kept only so that
# tests/test_model.py can check that monsoonscale.models.YNet is numerically identical. Do not edit.
import torch
import torch.nn as nn
import torch.nn.functional as F

class YNet(nn.Module):
    def __init__(self, in_channels, elev, clim, C=15, D1=64, D2=35, scale=4):
        # __init__ only CREATES the layers
        # in_channels : number of input variables (9 for lean, tp msl t2m , u10 v10 , u850 v850 , u500 v500)
        # elev        : (136, 144) scaled elevation map
        # clim        : (4, 136, 144) scaled monthly rainfall climatology (Jun..Sep)
        # C=15        : number of encoder blocks (= 30 conv layers), Table S3 number of layers in the encoder/decoder
        # D1=64       : number of feature channels in encoder/decoder, Table S3
        # D2=35       : number of channels in the upsampling part, Table S3
        # scale=4     : 1° -> 0.25° is a factor of 4
        super().__init__()
        self.C, self.scale = C, scale

         # ---------- fixed auxiliary maps ----------
        # register_buffer = store a tensor INSIDE the model that is NOT trained.
        # Benefit: model.to("cuda") moves it to the GPU automatically,
        # and it is saved together with the model weights.
        self.register_buffer("elev", torch.as_tensor(elev, dtype=torch.float32)[None, None])
        #   [None, None] adds two dimensions: (136,144) -> (1,1,136,144)
        #   = (batch, channel, height, width), the shape PyTorch conv layers expect
        self.register_buffer("clim", torch.as_tensor(clim, dtype=torch.float32))
        #   kept as (4,136,144); we pick the right month per day in forward()


        # part 1: encoder (downsampling) part
        #nn.ModuleList = list of layers, so we can loop over them in forward()
        # pytorch knows to register the parameters of all layers in the list, so they are trained

        self.enc = nn.ModuleList()
        for i in range(C):  # 15 number of blocks in the encoder/decoder, Table S3
            cin = in_channels if i == 0 else D1  # first block takes the input channels, rest take D1=64 channels
            self.enc.append(nn.Sequential(  # nn.Sequential = a block of layers that are applied in order
                nn.Conv2d(cin, D1, kernel_size=3, padding=1,stride=1),
                nn.ReLU(inplace=True),  # conv layer, padding=1 keeps the size the same
                nn.Conv2d(D1, D1, kernel_size=3, padding=1,stride=1),
                nn.ReLU(inplace=True)

            ))
# stride =1 + padding =1 keeps the size same with a 3 x3 kernel, so the output of each block is still (34,36)
   # 15 blocks of 2 conv layers each = 30 conv layers in the encoder, Table S3
   # 
   # part 1b : decoder (upsampling) part 
        self.dec = nn.ModuleList()
        for i in range(C):
            self.dec.append(nn.Sequential(
            nn.ConvTranspose2d(D1, D1, kernel_size=3, stride=1, padding=1),  # convTranspose = upsampling conv layer
            nn.ReLU(inplace=True),
            nn.Conv2d(D1, D1, kernel_size=3, padding=1)
            ))
            # no relu after the last convtranspose layer we add skip conncetions from the encoder to the decoder, so the output of the last block is still (34,36) then apply relu 

            # part 2 upsampling part
            self.up_conv1 = nn.Conv2d(D1, D2, 3, 1, 1)           # 64 -> 35 channels (still 34x36)
            self.up_conv2 = nn.Conv2d(D2, D2, 3, 1, 1)      
            # the bilinear upsampling layer is not a conv layer, so it has no parameters to train, we just use F.interpolate in forward()
            # 
            # 
            # PArt 3 fusion of static maps and upsampled features
            self.fuse1 = nn.Conv2d(D2 + 3, D1, 3, 1, 1)  # 35 + 5 = 38 channels -> 64 channels  
            self.fuse2 = nn.Conv2d(D1,1,kernel_size = 1,padding = 0,stride = 1)   # 1x1 conv: 64 -> 1 channel = rainfall; no padding

    def forward(self, x, month):
            # forward() defines the CALCULATION, run every time you call model(x, month).
            # x     : (B, in_channels, 34, 36) scaled ERA5 inputs, channel 0 = tp
            # month : (B,) integers 0=Jun, 1=Jul, 2=Aug, 3=Sep  (selects the climatology map)
            B = x.shape[0]    
            #encoder part
            skips , h = [], x
            for block in self.enc:
                h = block(h) # 2 conv and 2 relu layers
                skips.append(h) # remeber the output of each block for skip connections
                # skips[0] = after block 1 ... skips[14] = after block 15; all (B, 64, 34, 36)

            # decoder part
            for k , block in enumerate(self.dec):
                h = block(h)  # convtranspose + relu + conv2d
                j = self.C - 2 - k                               # index of the MIRRORED encoder block
                 # k=0  -> j=13 (encoder block 14), k=1 -> j=12, ..., k=13 -> j=0 (encoder block 1)
                 # (Encoder block 15 needs no skip: it is the decoder's input already.)
                if j >= 0:
                    h = h + skips[j]                             # ADD encoder features (RED-Net style skip)
                h = F.relu(h)   
                                                 # ReLU after the addition 
         # Skips let fine detail and gradients pass directly between early and late layers,
        # which makes a 60-layer network trainable.

            # ---------- upsampling ----------
            h = F.relu(self.up_conv1(h))                         # (B, 35, 34, 36)
            h = F.interpolate(h, scale_factor=self.scale,        # enlarge x4 in both directions
                            mode="bilinear", align_corners=False)  # -> (B, 35, 136, 144)
            h = F.relu(self.up_conv2(h))                         # refine at high resolution: (B, 35, 136, 144)

            # ---------- fusion ----------
            tp_up = F.interpolate(x[:, 0:1], scale_factor=self.scale,   # take channel 0 = coarse tp,
                                mode="bilinear", align_corners=False) # enlarge x4 -> (B, 1, 136, 144)
            # x[:, 0:1] (not x[:, 0]) keeps the channel dimension: (B,1,34,36)

            aux = torch.cat([
                self.elev.expand(B, -1, -1, -1),                 # copy elevation for every day in the batch: (B,1,136,144)
                self.clim[month].unsqueeze(1)                    # pick each day's month map: (B,136,144) -> (B,1,136,144)
            ], dim=1)                                            # join along channels -> (B, 2, 136, 144)

            h = torch.cat([h, tp_up, aux], dim=1)                # 35 + 1 + 2 = 38 channels: (B, 38, 136, 144)

            h = F.relu(self.fuse1(h))                            # (B, 64, 136, 144)
            return self.fuse2(h).squeeze(1)                      # (B, 1, 136, 144) -> remove channel dim -> (B, 136, 144)
            # No ReLU on the last layer (as in the paper): output can be slightly negative;
            # we clip to 0 when evaluating.



