import torch
import torch.nn as nn


class simam_module(torch.nn.Module):
    def __init__(self, channels = None, e_lambda = 1e-4):
        super(simam_module, self).__init__()

        self.activaton = nn.Sigmoid()
        self.e_lambda = e_lambda

    def __repr__(self):
        s = self.__class__.__name__ + '('
        s += ('lambda=%f)' % self.e_lambda)
        return s

    @staticmethod
    def get_module_name():
        return "simam"

    def forward(self, x):

        b, c, h, w = x.size()
        
        n =  c - 1

        x_minus_mu_square = (x - x.mean(dim=[1], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[1], keepdim=True) / n + self.e_lambda)) + 0.5

        return x * self.activaton(y)
class LMSA(nn.Module):
    
    def __init__(self,
                 num_electrodes: int = 62,
                 chunk_size: int = 200,
                 num_classes: int = 3,
                 depth: int = 9,
                 hid_channels_1: int = 24,
                 hid_channels_2: int = 9,
                 pool_size: int = 5):

        super(LMSA, self).__init__()
        self.channel_weight = nn.Parameter(torch.randn(depth, 1,
                                                       num_electrodes),
                                           requires_grad=True)
        self.siam=simam_module()
        nn.init.xavier_uniform_(self.channel_weight.data)

        self.time_conv = nn.Sequential(
            nn.Conv2d(depth,
                      hid_channels_1,
                      kernel_size=(1, 1),
                      groups=1,
                      bias=False),
            nn.BatchNorm2d(hid_channels_1),
            nn.Conv2d(hid_channels_1,
                      hid_channels_1,
                      kernel_size=(1, 64),
                      groups=hid_channels_1,
                      bias=False),
            nn.BatchNorm2d(hid_channels_1),
            nn.GELU(),
        )
        self.time_conv2 = nn.Sequential(
            nn.Conv2d(depth,
                      hid_channels_1,
                      kernel_size=(1, 1),
                      groups=1,
                      bias=False),
            nn.BatchNorm2d(hid_channels_1),
            nn.Conv2d(hid_channels_1,
                      hid_channels_1,
                      kernel_size=(1, 32),
                      groups=hid_channels_1,
                      bias=False),
            nn.BatchNorm2d(hid_channels_1),
            nn.GELU(),
        )
        self.time_conv3 = nn.Sequential(
            nn.Conv2d(depth,
                      hid_channels_1,
                      kernel_size=(1, 1),
                      groups=1,
                      bias=False),
            nn.BatchNorm2d(hid_channels_1),
            nn.Conv2d(hid_channels_1,
                      hid_channels_1,
                      kernel_size=(1, 16),
                      groups=hid_channels_1,
                      bias=False),
            nn.BatchNorm2d(hid_channels_1),
            nn.GELU(),
        )

        self.chanel_conv = nn.Sequential(
            nn.Conv2d(hid_channels_1,
                      hid_channels_2,
                      kernel_size=(1, 1),
                      groups=1,
                      bias=False),
            nn.BatchNorm2d(hid_channels_2),
            nn.Conv2d(hid_channels_2,
                      hid_channels_2,
                      kernel_size=(num_electrodes, 1),
                      groups=hid_channels_2,
                      bias=False),
            nn.BatchNorm2d(hid_channels_2),
            nn.GELU(),
        )

        self.norm = nn.Sequential(
            nn.AvgPool3d(kernel_size=(1, 1, pool_size)),
            nn.Dropout(p=0.65),
        )

        out = torch.ones((1, 1, num_electrodes, chunk_size))
        out = torch.einsum('bdcw, hdc->bhcw', out, self.channel_weight)

        out1 = self.time_conv(out)
        out2 = self.time_conv2(out)
        out3 = self.time_conv3(out)

        out = torch.cat((out1, out2, out3), dim=-1)

        N, C, H, W = out.size()

        out = self.chanel_conv(out)
        out = self.norm(out)
        n_out_time = out.cpu().data.numpy().shape
        self.classifier = nn.Linear(
            n_out_time[-1] * n_out_time[-2] * n_out_time[-3], num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x.unsqueeze_(1)
        x = torch.einsum('bdcw, hdc->bhcw', x, self.channel_weight)
        
        x_time = self.time_conv(x)
        x_time1 = self.time_conv2(x)
        x_time2 = self.time_conv3(x)

        x_time = torch.cat((x_time,x_time1,x_time2),dim=-1)

        x_time = self.siam(x_time)

        x = self.chanel_conv(x_time)
        x = self.norm(x)

        features = torch.flatten(x, 1)
        cls = self.classifier(features)
        return cls