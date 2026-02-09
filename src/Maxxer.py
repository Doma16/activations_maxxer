import cv2
import torch
import numpy as np
from tqdm import tqdm
from PIL import Image
from torchvision import transforms
import torch.nn.functional as F

class Maxxer:
    def __init__(
        self,
        model: torch.nn.Module,
        activation_type,
        input_shape,
        lr=None,
        epochs=None,
        name_of_activation=None,
        position=None,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model
        self.input_shape = input_shape

        self.activation_type = activation_type
        self.name_of_activation = name_of_activation
        self.position = position if position else 0

        self.lr = lr if lr else 0.1
        self.epochs = epochs if epochs else 100

        self._activations_hook()
        self._to_cuda()

        self.activations = {}

    def _to_cuda(self):
        if self.device == "cuda":
            self.model.to(self.device)

    def _forward_hook(self, name):
        def hook_f(module, input, output):
            self.activations[name] = output

        return hook_f

    def _activations_hook(self):
        if self.name_of_activation is not None:
            for name, module in self.model.named_modules():
                if (
                    isinstance(module, self.activation_type)
                    and self.name_of_activation == name
                ):
                    module.register_forward_hook(self._forward_hook(name))
        else:
            for name, module in self.model.named_modules():
                if isinstance(module, self.activation_type):
                    module.register_forward_hook(self._forward_hook(name))

    def all_named_modules(self):
        named_modules = []
        for name, module in self.model.named_modules():
            named_modules.append((name, type(module)))
        return named_modules

    def optimize(self, input_image=None, animate=False):
        x = torch.rand(size=(self.input_shape), device=self.device, requires_grad=True)
        if input_image:
            im = Image.open(input_image)
            to_tensor = transforms.ToTensor()
            im = to_tensor(im)
            im = im[:3, :, :].unsqueeze(0)
            # im = F.interpolate(im, size=self.input_shape[-2:], mode="bilinear")
            x = im.to(self.device)
            x.requires_grad_(True)

        optimizer = torch.optim.Adam([x], lr=self.lr)

        frames = []
        for epoch in tqdm(range(self.epochs)):
            optimizer.zero_grad()
            _ = self.model(x)

            loss = 0
            for name, value in self.activations.items():
                loss += -value[0, self.position].mean()

            loss += torch.sqrt((x**2).mean())  # L2
            # loss += x.mean()

            loss.backward()
            optimizer.step()

            with torch.no_grad():
                q25 = torch.quantile(x.view(x.size(0), -1), 0.20, dim=1).view(-1,1,1,1)
                q75 = torch.quantile(x.view(x.size(0), -1), 0.80, dim=1).view(-1,1,1,1)
                x.clamp_(min=q25, max=q75)
                x_min = x.view(x.size(0), -1).min(dim=1)[0].view(-1,1,1,1)
                x_max = x.view(x.size(0), -1).max(dim=1)[0].view(-1,1,1,1)
                x[:] = (x - x_min) / (x_max - x_min + 1e-8)

            if animate and epoch % 2 == 0:
                frame = x.cpu().detach().squeeze().permute(1, 2, 0).numpy()
                frame = (frame - frame.min()) / (frame.max() - frame.min())
                frame = np.round(frame * 255).astype(np.uint8)
                frames.append(frame)
                cv2.imshow("Maxxing: ", frame)
                key = cv2.waitKey(200)
                if key == 27:
                    break

            self.activations.clear()

        return x, frames