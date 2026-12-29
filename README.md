# Custom Inference

This repository contains inference engines that are each written for one model on one device.

A general program such as llama.cpp has to support many models and many devices. An engine for one model on one device can be designed around the bottleneck of that device. To find it, the time of each part is measured first. The design is then changed where most of the time is spent.

The repository has one engine at present. Both generation speeds were measured on the same machine with a 256K context, in tokens per second (t/s).

| Engine | Device | Model | llama.cpp | This engine |
|---|---|---|---:|---:|
| [rtx4090-glimmer](rtx4090-glimmer) | RTX 4090 | Muse Glimmer 1.5 30B | 113 t/s | 191 t/s |

Each engine has its own folder, which is named after the device and the model. The README in the folder explains where the bottleneck was and what was changed. It also shows how to build and run the engine.

<p align="center">
  <img src="rtx4090-glimmer/images/speed.png" width="640" alt="Bar chart of the generation speed of llama.cpp and rtx4090-glimmer for six prompts"><br>
  <em>Generation speed of rtx4090-glimmer by type of prompt</em>
</p>

## Licence

The code is released under the [MIT licence](LICENSE). The model files are not part of this repository and have their own licence.
