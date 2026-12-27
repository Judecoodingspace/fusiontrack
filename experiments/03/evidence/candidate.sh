git -c credential.helper= clone --depth 1 --no-checkout https://github.com/fundamentalvision/Deformable-DETR.git "$D"
git -C "$D" checkout HEAD -- models/ops LICENSE
git -C "$D" rev-parse HEAD
