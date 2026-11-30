# Traffic Sign Classification with GTSRB

This project teaches a computer to recognize German traffic signs from photos. It was built for the ARTI 404 Image Processing course at Imam Abdulrahman Bin Faisal University.

A lot of real road photos are dark or washed out, so we wanted to see if cleaning up the image first helps the model read the sign. We tried two contrast fixes, Histogram Equalization (HE) and CLAHE, with two models: a small CNN trained from scratch and MobileNetV2, a lightweight model that could run inside a car.

## What we found

- The small CNN with CLAHE did best, with 96.5% accuracy on the test set.
- CLAHE helped both models. Plain HE helped MobileNetV2 but slightly hurt the CNN.
- The biggest gains were on the darkest photos, which is where the fix is needed most.
- The simple CNN beat MobileNetV2 by a wide margin on these small images.

## What's inside

- `GTSRB_Traffic_Sign_Classification.ipynb` is the full project: loading the data, preprocessing, training, and results with charts.
- `data/GTSRB/` holds the dataset (about 39,000 training and 12,600 test images across 43 sign types).

## How to run it

1. Install Python 3 with `tensorflow`, `opencv-python`, `scikit-learn`, `pandas`, `matplotlib` and `statsmodels`.
2. Open the notebook in Jupyter or Google Colab.
3. Run the cells from top to bottom.

Training runs on a normal CPU, it just takes a while.
