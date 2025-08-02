import torch
import torch.nn as nn
from .bitlinear import BitLinear
import os
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
import pandas as pd
import time
from matplotlib import colors


class ParamSaver:
    def __init__(self, model, save_path):
        self.model = model
        self.epoch = 0
        self.step = 0
        self.save_path = save_path
        self.extension = ".pth.tar"
        self.prefix = "param"

    def save(self):
        state = {
            "epoch": self.epoch,
            "step": self.step,
            "model_state_dict": self.model.state_dict(),
        }
        torch.save(
            state,
            f"{self.save_path}/{self.prefix}_epoch_{self.epoch}_step_{self.step}{self.extension}",
        )

    def update_epoch(self):
        self.epoch += 1
        self.step = 0

    def update_step(self):
        self.step += 1


def replace_linear_with_bitlinear(model):
    """
    Recursively replace all nn.Linear layers in the model with BitLinear layers.
    """
    for name, module in model.named_children():
        if isinstance(module, nn.Linear) and "head" not in name:
            setattr(
                model,
                name,
                BitLinear(
                    module.in_features, module.out_features, module.bias is not None
                ),
            )
        else:
            replace_linear_with_bitlinear(module)
    return model


def visualize_param(param_dir, module_name, start_epoch=0, end_epoch=9, max_step=47):
    float_params = []
    ternary_params = []
    ternary_scales = []
    for epoch in range(start_epoch, end_epoch + 1):
        for step in range(max_step + 1):
            file_path = os.path.join(
                param_dir,
                f"param_epoch_{epoch}_step_{step}.pth.tar",
            )
            state = torch.load(file_path, map_location="cpu")
            model_state = state["model_state_dict"]
            float_param = model_state[module_name]
            scale = float_param.abs().mean()
            print(scale)
            ternary_param = torch.clamp((float_param / scale).round(), min=-1, max=1)
            if len(float_params) == 0:
                float_params.append(np.zeros_like(float_param.numpy()))
            else:
                float_params.append(
                    np.abs((ternary_param.numpy() - ternary_params[-1]))
                )
            ternary_params.append(ternary_param.numpy())
            ternary_scales.append(scale.item())
    H, W = float_params[0].shape
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle("Parameter Visualization", fontsize=16)

    cmap_colors = ["red", "white", "blue"]
    custom_cmap = colors.ListedColormap(cmap_colors)
    bounds = [-1.5, -0.5, 0.5, 1.5]
    norm = colors.BoundaryNorm(bounds, custom_cmap.N)
    im1 = axs[0].imshow(
        np.zeros((H, W)),
        cmap=custom_cmap,
        norm=norm,
        interpolation="nearest",
    )
    im2 = axs[1].imshow(
        np.zeros((H, W)), cmap=custom_cmap, norm=norm, interpolation="nearest"
    )

    # Set titles for each subplot
    axs[0].set_title("Ternary change")
    axs[1].set_title("Ternary param")

    # Turn off axes ticks for cleaner image display
    for ax in axs:
        ax.axis("off")

    fig.tight_layout(
        rect=[0, 0.03, 1, 0.95]
    )  # Adjust layout to make space for suptitle

    def init():
        """
        Initializes the animation by setting the initial state of all image data.
        Returns all artists that will be updated in each frame.
        """
        im1.set_data(np.zeros((H, W)))
        im2.set_data(np.zeros((H, W)))
        return im1, im2

    # --- 3. Define Update Function for the Animation ---
    def update(frame):
        """
        This function will be called for each frame of the animation.
        It updates the image data for all three subplots.
        """
        im1.set_data(float_params[frame])
        im2.set_data(ternary_params[frame])
        return im1, im2

    # --- 4. Create the Animation Object ---
    # frames: Number of frames in the animation
    # interval: Delay between frames in milliseconds (e.g., 100ms = 10 FPS)
    # blit=True: Optimizes drawing by only redrawing what has changed.
    #            Requires init_func to return all artists to be updated.
    FPS = 2
    ani = FuncAnimation(
        fig,
        update,
        frames=range(len(float_params)),
        init_func=init,
        interval=1000 / FPS,  # Convert FPS to milliseconds
        blit=True,
    )

    # --- 5. Save the Animation to File ---
    # You need to have 'ffmpeg' or 'imagemagick' installed on your system
    # and accessible in your PATH for saving video/GIF files.

    output_filename = module_name + ".mp4"
    print(f"Saving animation to {output_filename}...")
    start_time = time.time()
    try:
        # Use ffmpeg writer for MP4
        ani.save(
            output_filename, writer="ffmpeg", fps=FPS, dpi=200
        )  # fps should match interval
        print("Animation saved successfully!")
    except ValueError as e:
        print(f"Error saving animation: {e}")
        print("Please ensure 'ffmpeg' is installed and in your system's PATH.")
        print("For GIF, you might need 'imagemagick' and use writer='imagemagick'.")
        print("Example: ani.save('three_animations.gif', writer='imagemagick', fps=10)")
    except Exception as e:
        print(f"An unexpected error occurred during saving: {e}")
    end_time = time.time()
    print(f"Time taken to save animation: {end_time - start_time:.2f} seconds")


def visualize_curve(checkpoint_dirs):
    for checkpoint_dir in checkpoint_dirs:
        csv_name = os.path.join("checkpoints/" + checkpoint_dir, "summary.csv")
        data = pd.read_csv(csv_name)
        epochs = data["epoch"].tolist()
        train_loss = data["train_loss"].tolist()
        eval_loss = data["eval_loss"].tolist()
        acc = data["eval_top1"].tolist()

        fig, ax1 = plt.subplots(figsize=(12, 8))
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss", color="tab:blue")
        ax1.plot(epochs, train_loss, label="Train Loss", color="tab:blue")
        ax1.plot(epochs, eval_loss, label="Eval Loss", color="tab:orange")
        ax1.tick_params(axis="y", labelcolor="tab:blue")
        ax2 = ax1.twinx()
        ax2.set_ylabel("Accuracy", color="tab:green")
        ax2.plot(epochs, acc, label="Eval Top-1 Accuracy", color="tab:green")
        ax2.tick_params(axis="y", labelcolor="tab:green")

        plt.title(f"Training Curve for {checkpoint_dir}")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax2.legend(
            lines1 + lines2,
            labels1 + labels2,
            loc="upper left",
            fontsize=10,
            frameon=True,
            fancybox=True,
            shadow=True,
            borderpad=1,
        )
        plt.tight_layout()
        plt.savefig(f"{checkpoint_dir}_curve.png")
        plt.close(fig)
        print(f"Saved curve for {checkpoint_dir} to {checkpoint_dir}_curve.png")


if __name__ == "__main__":
    """
    checkpoint_dirs = [
        "ViT-Small-Ternary-Cifar100-20250724",
        "ViT-Small-Vanilla-Cifar100-20250724",
    ]
    visualize_curve(checkpoint_dirs)
    """

    """
    module_names = [
        "module.blocks.0.attn.qkv.weight",
        "module.blocks.0.attn.proj.weight",
        "module.blocks.0.mlp.fc1.weight",
        "module.blocks.0.mlp.fc2.weight",
    ]
    visualize_param(
        "checkpoints/20250725-110007-vit_small_patch16_224-224/",
        module_names[1],
        start_epoch=9,
        end_epoch=9,
    )
    """
    ckpt = torch.load(
        "checkpoints/ViT-Small-Ternary-Cifar100-20250724/checkpoint-360.pth.tar"
    )
    model = ckpt["state_dict"]
    weight = model["blocks.2.attn.qkv.weight"]
    print(weight.abs().mean())
