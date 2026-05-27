# GitHub Upload Guide

Target repository:

```text
https://github.com/DrYuki/LoFEC-NeRF.git
```

Run these commands from the root of this code-only directory:

```bash
git init
git add .
git commit -m "Initial LoFEC-NeRF code-only release"
git branch -M main
git remote add origin https://github.com/DrYuki/LoFEC-NeRF.git
git push -u origin main
```

Before pushing, confirm that the output of these commands is empty:

```bash
find . -type f -size +5M -print
find . -type f \( -name '*.pth' -o -name '*.pt' -o -name '*.ckpt' -o -name '*.npy' -o -name '*.npz' -o -name '*.mp4' -o -name '*.png' \) -print
```

Use GitHub Releases or an external archive for datasets, checkpoints, rendered
media, logs, and full reproducibility bundles.
