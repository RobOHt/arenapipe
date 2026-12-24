# ArenaPipe

Random training samples from many synchronized cameras, one decoded frame for every frame used.

**Live page:** https://arenapipe.robinzhongsh2.workers.dev

![A real basketball play frozen and seen from one of 36 cameras, above a grid of the frames a browser had to decode to show it](docs/page.jpg)

A model that learns 3D from many cameras is trained on samples such as eight views of one random moment. Camera files are bad at that. Compressed video stores most frames as changes to the one before, so a decoder has to start at the last keyframe and work through everything after it. In one of the two rigs here that means 25 decoded frames for each one that gets used, and in the other 129.

`SweepLoader` draws the whole list of random samples first, plans one forward pass over the camera files that covers them, and hands the samples out in a shuffled order. The files stay as they are and the pixels are the same.

## What I measured

The footage is [VRU Basketball](https://huggingface.co/datasets/BestWJH/VRU_Basketball), real professional games from 34 and 36 synchronized cameras. A sample is 8 random views of one random moment at 512 x 288.

<!-- results:start -->
**36 cameras around a full arena, 4K.** 28 seconds, a keyframe every 2 seconds, 3,150 samples in a full pass.

| What is on disk | How it is read | Size | Decoded per frame used | Samples per second |
| :--- | :--- | ---: | ---: | ---: |
| Camera files, untouched | PyTorch DataLoader with torchcodec | 7.56 GB | 25.5 | 1.1 |
| Camera files, untouched | one sample at a time, PyAV | 7.56 GB | 25.5 | 1.3 |
| **Camera files, untouched** | **one sweep, this loader** | **7.56 GB** | **1.0** | **32.5** |

**34 cameras on one half of the court, 1080p.** 10 seconds, one keyframe at the start of each file, 1,062 samples in a full pass.

| What is on disk | How it is read | Size | Decoded per frame used | Samples per second |
| :--- | :--- | ---: | ---: | ---: |
| Camera files, untouched | PyTorch DataLoader with torchcodec | 0.78 GB | 129.0 | 0.9 |
| Camera files, untouched | one sample at a time, PyAV | 0.78 GB | 129.0 | 1.0 |
| Keyframe every 50 frames | encoded again, one sample at a time | 0.35 GB | 26.3 | 8.0 |
| Keyframe every 25 frames | encoded again, one sample at a time | 0.37 GB | 13.3 | 14.5 |
| Keyframe every 10 frames | encoded again, one sample at a time | 0.46 GB | 5.6 | 28.2 |
| Keyframe every 5 frames | encoded again, one sample at a time | 0.64 GB | 3.0 | 40.0 |
| Keyframe every 2 frames | encoded again, one sample at a time | 1.06 GB | 1.5 | 55.7 |
| Every frame a keyframe | encoded again, one sample at a time | 1.91 GB | 1.0 | 62.0 |
| One JPEG per frame | one sample at a time | 5.62 GB | 1.0 | 179.3 |
| **Camera files, untouched** | **one sweep, this loader** | **0.78 GB** | **1.0** | **133.6** |
<!-- results:end -->

- **The re-encoded copies all have the same quality**, 46.5 dB luma PSNR against the camera files (VMAF about 97.6). They can be smaller than the originals because the originals are loosely compressed. A keyframe every 10 frames is a good choice if a second copy and a little quality loss are fine.
- **Methods that fetch samples one by one were timed for 8 to 40 seconds**, three times each, on samples spread evenly over the full list by cost. The rates are scaled to the average cost of the full list, which moved them by at most 4%. The sweep and the JPEGs were timed on the full list, three times. The table has the medians, and [`bench/results`](bench/results) has every run.
- **All files were in memory before timing**, so this is decoding and not disk or network.
- **No NVIDIA hardware was used.** NVDEC has to start at the keyframe as well, so the decoded frame counts carry over and the speeds don't.

## What it costs

**Memory for shuffling.** Samples finish in the order the footage plays, so finished ones are held back and let out at random. Holding more mixes better. This is the 4K rig with batches of 16, and the timings above hold 1,024.

<!-- shuffle:start -->
| Samples held back | Pairs in a batch from the same second | Memory for samples |
| ---: | ---: | ---: |
| 0 | 97.8% | 0.6 GB |
| 64 | 61.6% | 0.8 GB |
| 256 | 28.1% | 1.5 GB |
| 512 | 17.2% | 2.4 GB |
| 1,024 | 10.5% | 4.2 GB |
| true shuffle | 7.1% | |
<!-- shuffle:end -->

The open decoders come on top of that.

**Many samples from each clip.** The gain comes from sharing decoded frames, so with a handful of samples per clip a sweep is hardly better than seeking. It never decodes more. `arenapipe check FOLDER` works this out for your own files:

```
$ arenapipe check long360
36 cameras, 3840x2160 hevc, 700 moments at 25 fps, 7.6 GB
Keyframes about every 50 frames, at the same moments in every camera.

Samples of 8 views
   samples in a pass             decoded per frame used           video read per sample
                            one by one            sweep       one by one          sweep
                  31              24.0             20.6          61.3 MB        51.9 MB
                 315              24.4              8.2          61.9 MB        20.0 MB
               3,150              25.5              1.0          64.1 MB         2.4 MB

The largest pass holds up to 1,188 samples in memory, 4.2 GB at 512x288.
No problems found in the files.
```

## Using it

```bash
pip install git+https://github.com/RobOHt/arenapipe
arenapipe check path/to/camera/files
```

```python
from arenapipe import Spec, SweepLoader, open_rig

rig = open_rig("long360/")                       # one video file per camera
loader = SweepLoader([rig], Spec(views=8), count=3150, pool=1024)

for sample in loader:
    sample.pixels                                # views x frames x height x width x 3, uint8
    sample.valid                                 # False where a file couldn't be read
    sample.views, sample.moment

state = loader.state_dict()                      # small enough to save after every batch
```

- **Restarts.** The order is worked out before anything is decoded, so it doesn't depend on thread timing. A new loader with the saved state continues with exactly the samples that hadn't been delivered, and skips footage it no longer needs.
- **Bad cameras.** A file that can't be read is left out of the draw. A file that breaks while the job runs gives masked views and the rest of the sample still arrives. Frames are matched by their timestamps, so dropped frames don't shift a camera against the others.
- **Files with more keyframes** are swept in shuffled stretches, and the reader jumps ahead when a keyframe is closer than the next frame it needs.

## How it was tested

```bash
uv venv && uv pip install -e '.[dev,bench]'
pytest -n 6          # the loader
npm install && npm test   # the page's own copy of the cost rules, against the Python index
node web/uat/flows.mjs https://arenapipe.robinzhongsh2.workers.dev/ desktop
```

- The test videos have the camera and frame number drawn into every picture in black and white blocks. The tests read them back from the pixels a loader returns, so a wrong frame can't pass. That covers H.264 and HEVC, with and without B-frames, closed and open groups, and dropped frames.
- Every sample from a sweep has the same hash as the same sample fetched on its own, on the test videos and on both real rigs (`bench/verify.py`).
- 80 random mixes of footage and settings check that each sample comes out once, that a sweep never decodes more than seeking, and that memory stays under the planned peak.
- One test kills the process twice with `kill -9` and compares what came out with a run that was left alone.
- The page is driven in Chrome at desktop and phone size. The run checks that a camera file and a moment file give the same picture, and that the frames lit on the grid match the arithmetic.

## Repeating it

The scenes are a 9.6 GB download.

```bash
python bench/bench.py data/vru/gzall --name court-1080p --out bench/results/court-1080p.json
python bench/quality_sweep.py data/vru/gzall --work data/sweep/enc --out bench/results/keyframe-spacing-1080p.json
python bench/reencode.py data/vru/gzall --sweep bench/results/keyframe-spacing-1080p.json --work data/copies --out bench/results/copies-1080p.json
python tools/make_play.py data/vru/long360/long360 data/play/base --cache data/cache --width 640 --height 360 --crf 24
```

`tools/court.py` turns the dataset's calibration into metres from the painted lanes (6 cm mean error) and aims all 36 cameras at the same spot, which is what makes the swing on the page smooth.

## Related work

- [NVIDIA ACCV-Lab](https://nvidia.github.io/ACCV-Lab/contained_package_docs_mirror/on_demand_video_decoder/docs/intro.html) decodes and caches groups of frames on the GPU for multi camera training.
- [LeRobot](https://huggingface.co/docs/lerobot/main/video_encoding_parameters) stores robot videos with a keyframe every two frames.
- [Rethinking Video Storage for AI Training](https://arxiv.org/abs/2610.33079) changes which frames depend on which.

## Credits

Footage: VRU Basketball by Jiahao Wu and colleagues, from [AVS-VRU](https://www.avs.org.cn/index/list?catid=23), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), published with [Swift4D](https://openreview.net/forum?id=c1RhJVTPwT) and [LocalDyGS](https://arxiv.org/abs/2507.02363). The page shows six seconds of it, turned, scaled and encoded again.

I built this while applying for the platform infrastructure role at Peripheral Labs, who had no part in it. The first version of this repo, from 22 December 2026, simulated a replay pipeline with made up timings. This one replaces it. The code is under the MIT license.
