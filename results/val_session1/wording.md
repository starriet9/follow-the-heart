# Headline wording (PRESPEC section 5), filled from `val_new/metrics.json`

**validation split, not the test result.** (The sentence templates are for the test set.)

Main training length: 6 epochs (VLM-A = `vlm_a_ep6`). Each part names the rule that selected it.

Precondition L (LV mean IoU, VLM-A minus prior): 0.247 (95% interval [0.221, 0.275]) -> holds.

## If L holds

**Headline.** On the CAMUS test set (50 patients, apical two- and four-chamber views, end-diastolic and end-systolic frames), a Qwen2.5-VL-7B tuned with LoRA on its language model, vision tower frozen (the main recipe; "the VLM" below), localizes the left ventricle (mean IoU 0.809; image-blind box 0.562; U-Net 0.888). Between end-diastole and end-systole its boxes follow 0.759 of the change and 0.541 of the patient-specific part of it (U-Net 0.931 and 0.769). (sentence template is for the test set)

**P1** (interval above 0). On the patient-specific part the U-Net follows more than the VLM (U-Net minus VLM 0.228, 95% interval [0.106, 0.355]).

**P2** (interval includes 0). A detector trained on the same boxes follows 0.676 of the patient-specific part. It is not separated from the VLM (detector minus VLM 0.135, 95% interval [-0.050, 0.287]); this test comparison does not show whether the box labels suffice for more responsiveness than the VLM reached.
**After P2** (always). This is one detector recipe, not a controlled ablation of the differences between the two models; LV mean IoU is 0.809 for the VLM and 0.885 for the detector.
**Cross-validation** (the five folds are not all complete). The cross-validation was not completed.

**Training length** (always). At 3 epochs the VLM follows 0.496 of the patient-specific part (mean IoU 0.802); on the patient-specific part, 6 epochs minus 3 epochs is 0.045 (95% interval [-0.056, 0.159]).

**Second seed** (run). With a second training seed the VLM follows 0.482 of the patient-specific part; U-Net minus VLM and detector minus VLM are 0.287 and 0.194 against the seed-0 comparators, and 0.342 and 0.158 against the seed-1 comparators.

**Vision tower** (run; first interval above 0; U-Net minus vision-tower run includes 0). With LoRA also on the vision tower the model follows 0.768 of the patient-specific part (vision-tower run minus main recipe 0.227, 95% interval [0.101, 0.340]) and reaches LV mean IoU 0.874 (vision-tower run minus main recipe 0.065, 95% interval [0.054, 0.076]); seed 0 of each recipe. U-Net minus vision-tower run is 0.001 (95% interval [-0.105, 0.105]) on the patient-specific part and 0.014 (95% interval [0.005, 0.023]) on LV mean IoU; detector minus vision-tower run is -0.092 (95% interval [-0.301, 0.089]) and 0.011 (95% interval [0.002, 0.020]). On the patient-specific part the U-Net and the vision-tower run are not separated.

**Vision tower, second seed** (trained). A second training seed of the vision-tower recipe follows 0.798 of the patient-specific part and reaches LV mean IoU 0.878. Averaged over the two seeds of each recipe, vision-tower minus main recipe on the patient-specific part is 0.271 (95% interval [0.161, 0.364]); U-Net minus the mean of the two vision-tower seeds is -0.014 (95% interval [-0.119, 0.086]).

**Localization** (always; the detector's interval is above 0, so the extra sentence follows). On LV mean IoU, detector minus VLM is 0.076 (95% interval [0.063, 0.089]) and U-Net minus VLM is 0.079 (95% interval [0.067, 0.091]). For localization, the box labels were sufficient for more than the VLM reached.

**Comparator seeds** (always). With the other two detector seeds, detector minus VLM on the patient-specific part is 0.099 and 0.230, and 0.155 (95% interval [0.024, 0.271]) against the mean of the three seeds; for the U-Net, 0.283 and 0.266, and 0.259 (95% interval [0.139, 0.385]).

**Left atrium** (always). For the left atrium, comparator minus VLM on the patient-specific part is -0.084 (95% interval [-0.248, 0.082]) for the detector and -0.006 (95% interval [-0.156, 0.160]) for the U-Net; on mean IoU, 0.126 (95% interval [0.106, 0.148]) and 0.133 (95% interval [0.113, 0.155]).

**One patient left out** (always). Leaving out any one patient, U-Net minus VLM on the patient-specific part ranges from 0.187 to 0.247, and detector minus VLM from 0.113 to 0.209.

**Consequence** (always). The box-area change implied by the VLM's boxes is 0.813 (95% interval [0.724, 0.903]) of the true box-area change (U-Net 0.978).

**Label source** (run; rule met). For LV localization, a VLM trained on 100 expert-labeled and 300 detector-labeled patients was within 0.02 mean IoU of the VLM trained on 400 expert-labeled patients (400-expert run minus mixed run -0.008, 95% interval [-0.016, 0.000]; one run each).

**Limits** (always). The intervals reflect the sampling of patients for these trained models, not run-to-run training variation. Noise in the reference boxes lowers every slope, so a value of 1 is not expected even from a perfect model; the U-Net value is given as a practical reference.

