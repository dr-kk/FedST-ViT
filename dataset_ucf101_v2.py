from pathlib import Path
import torch

from exp2b_fedstvit_stageprotected_ucf101 import (
    UCF101Dataset,
    decode_video_pyav,
)


class UCF101DatasetV2(UCF101Dataset):

    def __init__(
        self,
        root,
        split_dir,
        mode="train",
        split=1,
        num_frames=16,
        transform=None,
    ):
        if mode not in ("train", "val", "test"):
            raise ValueError(f"Invalid mode: {mode}")

        super().__init__(
            root,
            split_dir,
            train=(mode != "test"),
            split=split,
            num_frames=num_frames,
            transform=transform,
        )

        self.mode = mode

        if mode == "val":
            self.samples = []
            list_file = Path(split_dir) / f"vallist{split:02d}.txt"

            for line in list_file.read_text().splitlines():
                if line.strip():
                    rel, label = line.split()
                    self.samples.append(
                        (Path(root) / rel, int(label) - 1)
                    )

        if not self.samples:
            raise RuntimeError(f"Empty dataset: {mode}")

    def __getitem__(self, index):
        path, label = self.samples[index]

        try:
            video = decode_video_pyav(path)

            if video.shape[0] == 0:
                raise ValueError("Empty video")

            ids = torch.linspace(
                0,
                video.shape[0] - 1,
                self.num_frames,
            ).round().long()

            video = video[ids].permute(0, 3, 1, 2)

            if self.transform is not None:
                video = self.transform(video)

            return video, label

        except Exception as e:
            raise RuntimeError(
                f"Decode failure [{self.mode}]: {path}"
            ) from e
