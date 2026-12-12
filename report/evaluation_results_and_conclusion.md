# Evaluation: Results and analysis, Conclusion (Role D draft)

Figure letters (X, Y, P, Q, Z, A, B) are placeholders for the final figure numbers.

## Results and analysis

### 1 Overall results (Table 1)

Table 1 reports the evaluation results of the final CNN and ResNet-32 on the GTSRB test set (12,630 images). Both models achieved a test accuracy above 99%. The final CNN's test accuracy was 99.33%, with 85 errors. ResNet-32's test accuracy was 99.11%, with 112 errors. Their top-3 accuracy (99.88% vs 99.78%) and macro-F1 (0.9912 vs 0.9872) were also very close. The difference between the two models' test accuracies is only 0.22 percentage points. That is 27 images.

The results in Table 1 are from seed 42. We retrained the two models, using seeds 1 and 2. Across the three seeds, ResNet-32's test accuracy changed by at most 0.58 percentage points, and for the final CNN, that number is 0.15 percentage points. In all three runs, the final CNN was higher than ResNet-32 (by 0.22, 0.68, and 0.07 percentage points). However, the difference of 0.22 percentage points in Table 1 is smaller than ResNet-32's variation of 0.58 percentage points across seeds. The difference is too tiny to support the conclusion that one model is better. Seed 42 was run on a teammate's machine, while seeds 1 and 2 were run on a different machine. In addition, ResNet-32 (seed 42) used a slightly earlier code version (7 December).

The final CNN has 1.48 million parameters, and ResNet-32 has 1.86 million. After 3 runs of the inference speed test, we found that the final CNN took 0.035 to 0.036 ms per image, and ResNet-32 took 0.188 ms. For one batch of 64 images, the final CNN needed about one fifth of the time ResNet-32 spent. The measuring procedure is described in the Implementation section.

### 2 Training curves (Figures X, Y)

Figures X and Y show the training and validation curves of the final CNN and ResNet-32. Their convergence speeds cannot be compared directly because their training settings were different. The final CNN was fine-tuned for 5 epochs with an initial learning rate of 0.0001 and already reached about 99.4% training accuracy at epoch 1. In contrast, ResNet-32 was trained from scratch for 15 epochs with an initial learning rate of 0.001. For the final CNN, both validation loss and validation accuracy were best at epoch 2 (about 0.021 and 99.2%). After epoch 2, training loss continued to decrease, while validation loss rose to around 0.035 at epoch 4. The y axis covers only a small range, so the change looks big. Actually, the validation accuracy changed by at most 0.35 percentage points. So, there is only a small sign of overfitting for the final CNN.

ResNet-32's training accuracy rose from about 43% to about 96% in the first two epochs. From epoch 9, the validation accuracy stayed between 98.4% and 99.2%. From epoch 9 to epoch 15, the training loss and the validation loss just went up and down. The validation loss did not keep increasing, so there was no clear sign of overfitting. However, from epoch 9 to epoch 15, the gap between training accuracy and validation accuracy was at most about 1.5 percentage points. In epoch 1, the training accuracy (about 43%) was lower than the validation accuracy (about 79%). First, the training accuracy is the average over the full epoch, and in the first half of the epoch the model was still bad. The validation accuracy is measured after the epoch ends. Another reason might be that the images had data augmentation during training, which made them harder to recognise, while the validation images did not. These two points are facts in our code, but we did not measure or verify how much each of them contributes.

### 3 Confusion matrices and most confused pairs (Figures P, Q, Z)

Figures P and Q are the two models' normalized confusion matrices. Each row is a true class and each column is a predicted class, and the color represents the percentage of the images in this row that were predicted as this column's class. We can see that the diagonal is almost all dark. It means that for almost every class, the models correctly identified most of the images. There are 43 classes in total, so it is hard to see the light cells. So we picked the top 5 confused class pairs of each model and show them in Figure Z. For ResNet-32, the lightest cell on the diagonal is End of speed limit 80 (132 of 150 correct, 88%), while Keep right has more errors (30), but it does not look lighter in the figure (660 of 690 correct, about 95.7%). This is because the color represents the percentage, while Figure Z just looks at the number of errors.

The two models did not share the same top error pair. ResNet-32's errors were concentrated in its top pair: Keep right was misclassified as Roundabout in 30 images (about 26.8% of all its errors), which was more than three times as many as its second pair (8 images). In contrast, the final CNN's errors were more evenly distributed. Its two largest pairs were Speed limit 60 as Speed limit 80 (13 images) and Right-of-way as Beware of ice/snow (12 images). For ResNet-32, these 30 Keep right → Roundabout errors may come from the same physical sign with a sticker on it. However, this remains unverified because we visually inspected only 5 of those 30 images. ResNet-32 treated Keep right as Roundabout in all three seeds. The numbers are 30, 24, and 30 images. For the final CNN, the number of Keep right → Roundabout errors is at most 6.

### 4 Misclassified examples (Figures A, B)

Figures A and B show the first 16 misclassified test images for the final CNN and ResNet-32. These 16 images follow the order of the test set: they are the first 16 errors saved by the evaluation script. Among the final CNN's 16 cases, 11 were visually difficult images (6 overexposed, 3 occluded, and 2 too dark). The remaining 5 involved visually similar classes. Among ResNet-32's 16 cases, 15 were visually difficult (8 occluded, 4 too dark, and 3 hazy and blurry). The remaining one involved visually similar classes. Among the 32 errors, none was a clear image whose true class and predicted class do not look similar. Among these cases, 4 images were misclassified by both models. In addition, some errors may have come from repeated views of the same physical sign. For instance, ResNet-32's 8 occluded cases may come from only 4 signs, but this was not verified from dataset metadata. Because the inspected sample is small, these counts describe only the 16 cases per model. They do not indicate that the final CNN is weaker on overexposed images or that ResNet-32 is weaker on occluded images.

### 5 BelgiumTSC test

We did not retrain the models on BelgiumTSC. We just tested them on the BelgiumTSC images. We mapped BelgiumTSC's classes to GTSRB's classes. That is 22 classes, and 20 of them actually appear in the BelgiumTSC test set. In total, there are 952 images in these 20 classes. When we tested on the Belgian images, we kept all 43 output classes of the models. So, if a model gave a result that was not one of the 20 classes, it counted as an error. There was one class mapping that was only similar. It is Belgian C23. It maps to GTSRB's Vehicles over 3.5t prohibited. But the Belgian sign does not show the 3.5t limit. In the test set, C23 only has 3 images.

First, we look at the final CNN. Its accuracy on BelgiumTSC was 88.13% (839/952). Compared with GTSRB, it dropped 11.20 percentage points. For ResNet-32, the accuracy on BelgiumTSC was 92.44% (880/952), which was lower than its accuracy on GTSRB by 6.67 percentage points. We can guess that the models have learned some features that are German-specific.

Then we analyzed the difference between the two models on BelgiumTSC. We can see ResNet-32 got 41 more images correct than the final CNN. For the Children crossing class (90 images), ResNet-32 got 22 more correct (84 vs 62). That is more than half of the 41.

The classes are imbalanced. Among the 20 classes, there are 6 classes that have fewer than 10 images each, and the 4 largest classes have 541 images in total (56.8% of the 952). Since the images are not evenly distributed, we need to be careful when we compare the overall accuracy of the two models.

We cannot verify why the accuracy dropped, since our BelgiumTSC evaluation script did not record the predicted classes and did not store the misclassified images.

The results above are from the run with seed 42. We used seed 1 and seed 2 to retrain the models. In these two runs, ResNet-32 just got 2 and 15 more images correct than the final CNN. So we cannot draw the conclusion that ResNet-32 performs better on BelgiumTSC.

## Conclusion

Both models' test accuracy was above 99% on GTSRB. The final CNN was slightly higher than ResNet-32, by 0.22 percentage points, that is, 27 images. But this difference is so tiny that it is less than ResNet-32's own variation after changing the seed, which was at most 0.58 percentage points. So we cannot say which model is better in accuracy.

We checked the first 16 misclassified images of each model. We observed that most of these errors came from images that were hard to identify, because the quality was low (overexposed, too dark, occluded, or hazy). Another part of the errors came from similar signs. We found that none of these 32 errors was a clear image that did not look like the predicted class.

The accuracy of both models fell on BelgiumTSC. Our guess is that the models have learned some features specific to German signs.

We just checked the first 16 misclassified images of each model. In these 16 images, there are several images that seem to be of the same physical sign. So what we observed might not represent all the errors. Also, we only tested on 20 classes (952 images) from BelgiumTSC, and the classes are imbalanced. We also could not verify why the accuracy fell, because our BelgiumTSC evaluation script did not save the predicted classes or the misclassified images. So we can only give possible reasons.

In future work, we could take a look at every misclassified image, not only the first 16. We also need to count signs, not images, since the same sign may appear in many images. Also, we would like to add more Belgian images. We can use images from the BelgiumTSC Training set. One thing to mention: that is not data leakage, since we did not train our models on any Belgian images. We just use the Training set to test. In this way, the classes with few images can get more images. We also need to improve our BelgiumTSC evaluation script, so that it records the predicted classes and stores the misclassified images.

The two models performed very well. Their accuracies on GTSRB were very close. But the final CNN just needed about one fifth of the time ResNet-32 needed per image. So, in terms of sustainability, it may be better to choose the final CNN, since it is faster. In this way, we may save computation resources and energy. One thing to mention: we did not measure the energy use directly.

## For the Implementation section: timing procedure

Inference time was measured on a Windows laptop, using an NVIDIA RTX 4060 Laptop GPU and PyTorch 2.15.0. The inputs were randomly generated images of size 3×48×48, and the batch size was 64. We ran torch.cuda.synchronize() before starting the timer and before stopping it. In this way, the time includes the full GPU computation. First, we ran each model 10 times as a warm-up. Then, we started the timer and ran it 100 times, 6,400 images in total. We repeated this 3 times. In this speed test, we used the weights trained with seed 1. They have the same structure as the final models. The speed depends on the structure, not the values of the weights. In the evaluation reports, the final CNN took 0.076 ms per image and ResNet-32 took 0.797 ms. The two numbers were measured in two separate runs, and the conditions were not controlled. So we measured both models again, in the same run and on the same machine. In this report, we just use the new numbers.
