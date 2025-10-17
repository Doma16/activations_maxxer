from src.Maxxer import Maxxer

import torchvision
import torch.nn as nn
import matplotlib.pyplot as plt
import imageio

import argparse


def main(args):
    model = torchvision.models.alexnet(weights="DEFAULT")

    scale = args.scale
    maxxer = Maxxer(
        model=model,
        activation_type=getattr(nn, args.layer_type),
        input_shape=(1, 3, int(scale * 224), int(scale * 224)),
        epochs=args.epochs,
        lr=args.lr,
        name_of_activation=args.name,
        position=args.position,
    )

    for named_module in maxxer.all_named_modules():
        print(named_module)

    max_act, frames = maxxer.optimize(animate=True)
    max_act = max_act.cpu().squeeze().detach().permute(1, 2, 0).numpy()

    preview = (max_act - max_act.min()) / (max_act.max() - max_act.min())

    imageio.mimsave(f"gifs/max_act_{args.name}_{args.position}.gif", frames, duration=0.5)

    plt.imshow(preview)
    plt.show()


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=1)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--position", type=int, default=0)
    parser.add_argument("--name", type=str, default="features.8")
    parser.add_argument("--layer_type", type=str, default="Conv2d")
    parser.add_argument("--scale", type=float, default=1.0)
    return parser.parse_args()


if __name__ == "__main__":
    main(_parse_args())
