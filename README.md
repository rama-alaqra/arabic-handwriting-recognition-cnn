# Arabic Handwritten Character Recognition Using CNNs

Recognising the 28 handwritten Arabic letters with convolutional neural networks: custom CNNs, data augmentation, AlexNet and transfer learning.
Course project for ENCS5343 Computer Vision at Birzeit University (January 2024), by Rama Alaqra and Laith Swies, supervised by Dr. Aziz Qaroush.

**Live demo:** https://rama-alaqra.github.io/arabic-handwriting-recognition-cnn/
Draw an Arabic letter and a CNN recognises it instantly in your browser.

**Full report:** [Course_Project_Report.pdf](Course_Project_Report.pdf)

## Results

Test accuracy on the AHCD test set (3,360 images from writers not seen in training):

| Model | Parameters | Before augmentation | After augmentation |
|---|---|---|---|
| Model 1: two 5×5 convolutions | 4.7M | 91.40% | slightly higher |
| Model 2: CNN with batch normalisation | 19.7M | 95.12% | **96.22%** |
| Model 3: 8-layer VGG-style CNN | 351k | 93.54% | |
| AlexNet (input resized to 224×224) | | 87.40% | 91.07% |
| Transfer learning from a Russian-letter CNN | | 94.10% | 95.77% |

## Dataset

[AHCD](https://github.com/mloey/Arabic-Handwritten-Characters-Dataset): 16,800 handwritten Arabic letters (32×32, greyscale) written by 60 people. 13,440 training and 3,360 test images, 28 balanced classes.
Download the CSV files used by the scripts: https://drive.google.com/file/d/1ZQ8fSD6WgkXFBKIxMRBMn0-gTwzFjUvz/view?usp=sharing

## Code

| File | Task |
|---|---|
| [code/task1_2_model1.py](code/task1_2_model1.py) | Task 1 & 2: Model 1, then retrained with augmentation |
| [code/task1_2_model2.py](code/task1_2_model2.py) | Task 1 & 2: Model 2 |
| [code/task1_2_model3.py](code/task1_2_model3.py) | Task 1 & 2: Model 3 |
| [code/task3_alexnet.py](code/task3_alexnet.py) | Task 3: AlexNet |
| [code/task4_transfer_learning.py](code/task4_transfer_learning.py) | Task 4: transfer learning (needs the pre-trained model.h5) |

Built with Python, TensorFlow/Keras, NumPy, pandas and scikit-learn. Put the four AHCD CSV files next to a script and run it.

The live demo (index.html, model.js) uses a slimmed-down version of Model 3 (28k parameters, 95.7% test accuracy) retrained on the same data so it can run in a browser without a server.

## Figures from the report

![image](https://github.com/Rama1972001/Computer-Vision/assets/110572038/f7372ecb-088e-4351-b2e8-5beba088320e)

![image](https://github.com/Rama1972001/Computer-Vision/assets/110572038/3ef0ec17-2c43-4ffb-9d5d-1d0bb783f57e)

![image](https://github.com/Rama1972001/Computer-Vision/assets/110572038/c79d7d8c-39c3-4550-9376-394d819830f6)

![image](https://github.com/Rama1972001/Computer-Vision/assets/110572038/5596956c-954f-4b7d-a961-561dcd9048af)

![image](https://github.com/Rama1972001/Computer-Vision/assets/110572038/a523d1df-001f-4ed4-85d7-e0b39f438032)

![image](https://github.com/Rama1972001/Computer-Vision/assets/110572038/40d8b7f9-74a8-47bb-8abb-d86014449b8b)
