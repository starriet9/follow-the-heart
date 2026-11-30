# Headline wording (PRESPEC section 5), filled from `test/metrics.json`

Main training length: 6 epochs (VLM-A = `vlm_a_ep6`). Each part names the rule that selected it.

Precondition L (LV mean IoU, VLM-A minus prior): 0.206 (95% interval [0.180, 0.232]) -> holds.

## If L holds

**Headline.** On the CAMUS test set (50 patients, apical two- and four-chamber views, end-diastolic and end-systolic frames), a Qwen2.5-VL-7B tuned with LoRA on its language model, vision tower frozen (the main recipe; "the VLM" below), localizes the left ventricle (mean IoU 0.789; image-blind box 0.582; U-Net 0.884). Between end-diastole and end-systole its boxes follow 0.890 of the change and 0.649 of the patient-specific part of it (U-Net 0.927 and 0.752).

**P1** (interval includes 0). On the patient-specific part the VLM and the U-Net are not separated (U-Net minus VLM 0.102, 95% interval [-0.039, 0.232]).
**Cross-validation, P1.** In the 5-fold cross-validation over the 400 training patients (each patient predicted by models trained on the other 320), U-Net minus VLM on the patient-specific part is 0.175 (95% interval [0.126, 0.226]; patient sampling only, the five fold models taken as fixed). In this secondary analysis the fold U-Nets followed more than the fold VLMs.

**P2** (interval includes 0). A detector trained on the same boxes follows 0.709 of the patient-specific part. It is not separated from the VLM (detector minus VLM 0.060, 95% interval [-0.088, 0.202]); this test comparison does not show whether the box labels suffice for more responsiveness than the VLM reached.
**After P2** (always). This is one detector recipe, not a controlled ablation of the differences between the two models; LV mean IoU is 0.789 for the VLM and 0.884 for the detector.
**Cross-validation, P2.** In the 5-fold cross-validation over the 400 training patients (each patient predicted by models trained on the other 320), detector minus VLM on the patient-specific part is 0.145 (95% interval [0.098, 0.194]; patient sampling only, the five fold models taken as fixed). In this secondary analysis the fold detectors followed more than the fold VLMs.

**Training length** (always). At 3 epochs the VLM follows 0.608 of the patient-specific part (mean IoU 0.787); on the patient-specific part, 6 epochs minus 3 epochs is 0.041 (95% interval [-0.030, 0.113]).

**Second seed** (run). With a second training seed the VLM follows 0.659 of the patient-specific part; U-Net minus VLM and detector minus VLM are 0.093 and 0.050 against the seed-0 comparators, and 0.068 and 0.088 against the seed-1 comparators.

**Vision tower** (run; first interval includes 0; U-Net minus vision-tower run includes 0). With LoRA also on the vision tower the model follows 0.733 of the patient-specific part (vision-tower run minus main recipe 0.083, 95% interval [-0.048, 0.212]) and reaches LV mean IoU 0.873 (vision-tower run minus main recipe 0.085, 95% interval [0.072, 0.096]); seed 0 of each recipe. On the patient-specific part the vision-tower run and the main recipe are not separated. U-Net minus vision-tower run is 0.019 (95% interval [-0.048, 0.080]) on the patient-specific part and 0.011 (95% interval [0.003, 0.019]) on LV mean IoU; detector minus vision-tower run is -0.023 (95% interval [-0.102, 0.047]) and 0.011 (95% interval [0.004, 0.018]). On the patient-specific part the U-Net and the vision-tower run are not separated.

**Vision tower, second seed** (trained). A second training seed of the vision-tower recipe follows 0.733 of the patient-specific part and reaches LV mean IoU 0.873. Averaged over the two seeds of each recipe, vision-tower minus main recipe on the patient-specific part is 0.078 (95% interval [-0.033, 0.184]); U-Net minus the mean of the two vision-tower seeds is 0.019 (95% interval [-0.043, 0.077]).

**Localization** (always; the detector's interval is above 0, so the extra sentence follows). On LV mean IoU, detector minus VLM is 0.096 (95% interval [0.082, 0.108]) and U-Net minus VLM is 0.096 (95% interval [0.081, 0.110]). For localization, the box labels were sufficient for more than the VLM reached.

**Comparator seeds** (always). With the other two detector seeds, detector minus VLM on the patient-specific part is 0.098 and 0.078, and 0.079 (95% interval [-0.062, 0.215]) against the mean of the three seeds; for the U-Net, 0.077 and 0.104, and 0.094 (95% interval [-0.049, 0.230]).

**Left atrium** (always). For the left atrium, comparator minus VLM on the patient-specific part is 0.284 (95% interval [0.072, 0.513]) for the detector and 0.302 (95% interval [0.050, 0.561]) for the U-Net; on mean IoU, 0.130 (95% interval [0.110, 0.151]) and 0.130 (95% interval [0.110, 0.152]).

**One patient left out** (always). Leaving out any one patient, U-Net minus VLM on the patient-specific part ranges from 0.077 to 0.128, and detector minus VLM from 0.033 to 0.086.

**Consequence** (always). The box-area change implied by the VLM's boxes is 0.859 (95% interval [0.745, 0.972]) of the true box-area change (U-Net 0.985).

**Label source** (run; rule met). For LV localization, a VLM trained on 100 expert-labeled and 300 detector-labeled patients was within 0.02 mean IoU of the VLM trained on 400 expert-labeled patients (400-expert run minus mixed run -0.002, 95% interval [-0.012, 0.007]; one run each).

**Limits** (always). The intervals reflect the sampling of patients for these trained models, not run-to-run training variation. Noise in the reference boxes lowers every slope, so a value of 1 is not expected even from a perfect model; the U-Net value is given as a practical reference.

