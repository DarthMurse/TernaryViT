#!/bin/bash
python3 validate.py \
--data-dir /data2/imagenet/val/ \
--model vit_small_patch16_224 \
--checkpoint ./checkpoints/20250722-142730-vit_small_patch16_224-224/last.pth.tar