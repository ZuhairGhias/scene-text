# CS 521 Pixel experiment queue

Connect the Pixel 10 Pro and run this in PowerShell. The existing CS 521 Downloads folder contains the models, Python helpers and Android runtime. ADB must list the phone as authorized.

```powershell
python "$HOME\Downloads\CS521-DBNet-GPU\pixel-next\run.py"
```

| Experiment | What changes | Comparison |
| --- | --- | --- |
| Head upsampling | Two stride-2 upsamplers compute the four output positions directly, retaining FP32. | Optimized FP32 graph with IREE's built-in im2col at 320 × 192. |
| Stage 4 | Three FP32 matrix multiplies use a smaller output tile, giving each one 20 independent GPU workgroups instead of 10. | Same optimized FP32 control at 320 × 192. |
| Image size | Two convolutions use ordinary FP16 storage and FP32 accumulation. | FP16 against optimized FP32 at **each** of 320 × 192 and 640 × 384. The same 1,280 × 720 original photo is independently resized and padded for each input. |

Both arms use corrected Vulkan launches. The prior 320-pixel FP32 control issued three launches wider than the Pixel’s reported limit. The new models split oversized launches across two dimensions and preserve the output on the host. Use the fresh on-device FP32 timings for all performance claims.

The launcher reads the Pixel’s actual buffer and workgroup limits on connection. The 640-pixel case needs a single storage-buffer binding of 397,541,888 bytes. If the driver cannot confirm that capacity, the launcher records the reason and exports the completed smaller comparisons. The smaller models fit Vulkan’s guaranteed limits. [Khronos Vulkan limits](https://docs.vulkan.org/spec/latest/chapters/limits.html)

The resolution test uses ICDAR 2015 image `img_260`, a frame where a polygon previously moved under mixed precision. It is a sensitivity check on one known image. The preflight checksums the models, runners and reference maps. Each case checks the optimized FP32 output against its FP32 reference. The FP32 candidates must also agree with the Pixel FP32 control to the existing FP32 tolerance. Mixed-precision candidates have their own references. An absolute probability discrepancy above 0.002 against the matching mixed-precision reference stops timing for that case. This catches large numerical errors and does not establish dataset accuracy.

The launcher warms both models and times them back-to-back on the PowerVR GPU in 12 alternating ABBA/BAAB blocks. The paired runner compares each output with its standalone Pixel output before and after timing. Batch size is one. Timings cover one synchronous model invocation after loading the model and image. Each case records thermal status and the Android wake-lock state. It requests a temporary partial wake lock during timing where available and releases any lock it acquired.

Results export automatically to `pixel-next/results/<UTC timestamp>/summary.json`, alongside raw timings, output maps and thermal snapshots. A positive paired saving means lower latency than the FP32 control at the **same size**. For each case the report gives whole-detector milliseconds, percentage saved and the number of blocks the candidate won. Fixed-image probability-map and threshold changes are reported separately.

Use `--check` for an offline file check, `--only head`, `--only stage4`, or `--only resolution` for one experiment, and `--blocks 32` for a longer confirmation. If ADB lists multiple authorized Pixels or transports, select the intended one with `--serial`.

Build and validation details are in [head](head), [stage4](stage4), [legal320](legal320/manifest.json) and [large](large/verification.json). Imagination describes how multiple independent tasks let a shader cluster keep working while others wait. The 10-to-20 workgroup experiment tests that principle on this workload. [PowerVR compute guidelines](https://docs.imgtec.com/performance-guides/compute-recommendations/html/topics/utilisation/maximise-utilisation.html)

The additional [direct patch-read experiment](implicit/README.md) runs separately with `--only patch`. It tests one FP32 neck convolution against the same optimized control.

Run the [tiled transpose experiment](transpose/README.md) with `--only transpose` to compare both whole-detector time and the GPU time for a single data-layout conversion.

Run the [parallel dot-product experiment](reduction/README.md) with `--only dot` to test eight GPU threads per output score in the final FP32 scoring layer.
