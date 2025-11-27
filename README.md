# Omni-iEEG: A Large-Scale, Comprehensive iEEG Dataset and Benchmark for Epilepsy Research

## Overview

Omni-iEEG is a large-scale, comprehensive iEEG dataset and benchmark for epilepsy research. It contains 300+ patients, with over 172 hours of data.

## Getting Started

### Installation

```bash
git clone https://github.com/Omni-iEEG/Omni-iEEG.git
cd Omni-iEEG
conda create -n omni_ieeg python=3.10
conda activate omni_ieeg
pip install -e .
```
There is no hard dependency on the python version. We do recommend using python 3.10 or higher to run newer baseline models.

### Data Download

!!! We currently hosting our dataset on huggingface to ensure anonymity. We will release the dataset on OpenNeuro once the double-blind review is completed, stay tuned!

Please use the following command to download the dataset from the huggingface dataset. Please note that our full dataset is very large, around 150GB.

```bash
python omni_ieeg/dataloader/download_dataset.py --output_dir /path/to/save/dataset --folder sub-openieegDetroit001
```
Please note that if you do not specify the folder, this will download the full dataset, which is around 150GB, which might take a while and require a lot of memory / space. 
If you only want to download the metadata, like subject information, here is a list of files you can download:
- `--file derivatives/datasplit/final_split.csv`: This will download the final split file for all the subjects.
- `--folder derivatives/`: This will download all the files in the derivatives folder, including the HFO detection results, training and testing split information,and the doctor's annotation for HFOs.

### Data format

The downloaded dataset will be in BIDS format, with subfolders begeinning with `sub-` followed by subject id, and `ses-` followed by session id., and then `ieeg` subfolders.
Inside the `ieeg` subfolders, you will see the raw edf files ending with `.edf`, and corresponding channel annotation files ending with `.tsv`.

In the dataset/derivatives folder, we provide three additional subfolders:
- `datasplit`: containing the `final_split.csv` file, which contains the information of the train/val/test split. And `anatomical_mapping.csv` file, which contains the anatomical mapping from raw labels to the proposed labels.

- `hfo`: containing the HFO detection results for each patients, using STE, MNI, and Hilbert detectiong methods. All the results are in 1000Hz timestamps.

- `hfo_annotation`: It contains the doctor's annotation for 30,000+ HFOs events detected by the STE, MNI, and Hilbert methods. We already split them into train and test sets. each parquet file contains the HFOs waveforms, artifact (0 if it is artifact, 1 if it is not), and spike (0 if it is not spike, 1 if it is spike). 

## Usage
### Data loading
We provide helper function to load the dataset, get patient information, perform filtering, etc.
In `omni_ieeg/sample_script/sample_usage.py`, we provide a sample script to load the dataset and perform filtering.

```bash
python -m omni_ieeg.sample_script.sample_usage --dataset_folder /path/to/downloaded/dataset
```
This script will perform filtering on the dataset and print the number of channels for the first patient.

### Event-tasks

#### HFO Detection
We have provided a one-click script to perform HFO detection on the dataset.
```bash
python -m omni_ieeg.event_model.legacy_model_inference.hfo_detector --dataset_path /path/to/downloaded/dataset --resample_freq 1000
```
(Optional) You can also specify the save path to save the HFO detection results to a specific folder, by default it will save to the `derivatives/hfo` folder.
```bash
python -m omni_ieeg.event_model.legacy_model_inference.hfo_detector --dataset_path /path/to/downloaded/dataset --resample_freq 1000 --save_path /path/to/save/hfo_detection_results
```
Please note that this script will perform HFO detection on all the patients and edf files, which might take a while. We choose to resample the data to 1000Hz for easier downstream analysis.

#### Legacy Model (PyHFO, eHFO) classification
Please first use `omni_ieeg/event_model/legacy_model_inference/hfo_features.py` to extract the features. 
```bash
python -m omni_ieeg.event_model.legacy_model_inference.hfo_features --dataset_root /path/to/downloaded/dataset --output_folder /path/to/save/features --final_split_path /path/to/downloaded/dataset/derivatives/datasplit/final_split.csv --sample_rate 1000 --time_window 2000 --max_folder_size_gb 100
```

Please use `omni_ieeg/event_model/legacy_model_inference/pyhfo_classification.py` to perform the classification using PyHFO checkpoint. Note that we did not provide the checkpoint so you need to download it from the official PyHFO github repo.

```bash
python -m omni_ieeg.event_model.legacy_model_inference.pyhfo_classification --output_dir /path/to/save/hfo_classification_result --feature_dir /path/to/saved/hfo_features --pyhfo_artifact_pruning_path /path/to/pyhfo_artifact_pruning_model.tar --pyhfo_spike_pruning_path /path/to/pyhfo_spike_pruning_model.tar --device cuda:0
```

Please use `omni_ieeg/event_model/legacy_model_inference/eHFO_classification.py` to perform the classification using eHFO checkpoint. Note that we did not provide the checkpoint so you need to download it from the official eHFO github repo.

```bash
python -m omni_ieeg.event_model.legacy_model_inference.ehfo_classification --output_dir /path/to/save/efo_classification_result --feature_dir /path/to/saved/hfo_features --ehfo_artifact_path /path/to/ehfo_artifact_model.tar --ehfo_spike_path /path/to/ehfo_spike_model.tar --ehfo_ehfo_path /path/to/ehfo_ehfo_model.tar --device cuda:0
```

#### Training new event classification model
We provide many baseline models in `omni_ieeg/event_model/train/model_3label` folder. You can add your own model by following the same structure, and include that in the `omni_ieeg/event_model/train/model_3label/configs.py`

Then, you can use `omni_ieeg/event_model/train/train_3label.py` to train your model. Note that it requires training and testing features, which is in the `dataset/derivatives/hfo_annotation` folder.

```bash
python -m omni_ieeg.event_model.train.train_3label --model_name cnn --output_dir /path/to/save/event_train_output --training_feature_path /path/to/downloaded/dataset/derivatives/hfo_annotation/train --testing_feature_path /path/to/downloaded/dataset/derivatives/hfo_annotation/test
```

To evaluate the model, you can use `omni_ieeg/event_model/benchmark/benchmark.py` to perform the evaluation.



### Channel and Patient tasks
#### Use event-based model to perform channel-level analysis
Please use `omni_ieeg/channel_model/event_model_inference/inference_3label.py` to perform the classification using event-based model. Note that it use the same features generated by `omni_ieeg/event_model/legacy_model_inference/hfo_features.py`.

```bash
python -m omni_ieeg.channel_model.event_model_inference.inference_3label  --model_name cnn --output_dir /path/to/save/channel_event_inference --feature_path /path/to/downloaded/dataset/derivatives/hfo_annotation/test --model_path /path/to/save/event_train_output/cnn/3label/DATE/RUN_NUMBER/best_model.pth
```

#### Training new channel-level model
We provide many baseline models in `omni_ieeg/channel_model/train/model` folder. You can add your own model by following the same structure, and include that in the `omni_ieeg/channel_model/channel_model_train/configs.py`


You need to first generate the features using `omni_eeg\channel_model_train\features.py` and `omni_eeg\channel_model_train\features_infernece.py`. This will automatically extract features from all training and testing set.

```bash
python -m omni_ieeg.channel_model.channel_model_train.features --final_split_path /path/to/downloaded/dataset/derivatives/datasplit/final_split.csv --dataset_path /path/to/downloaded/dataset --save_path /path/to/save/features
```

```bash
python -m omni_ieeg.channel_model.channel_model_train.features_inference --final_split_path /path/to/downloaded/dataset/derivatives/datasplit/final_split.csv --dataset_path /path/to/downloaded/dataset --save_path /path/to/save/features_inference
```

Then, you can use `omni_ieeg/channel_model_train/train.py` to train your model using the features you just extracted.

```bash
python -m omni_ieeg.channel_model.channel_model_train.train --model_name cnn --base_output_dir /path/to/save/channel_train_output/ --feature_path /path/to/save/features --test_feature_path /path/to/save/features_inference
```

To evaluate the model, you can use `omni_ieeg/channel_model/benchmark/evaluation_channel.py` to perform the evaluation on segment-based models, and use `omni_ieeg/channel_model/benchmark/evaluation_event.py` to perform the evaluation on event-based models.

Note that to evaluate the event based models, you need to have results from pyhfo, ehfo, and your model together.

### Exploratory Tasks
There many potential tasks you can perform on the dataset. We provide script to run anatomical location classification tasks in `omni_ieeg/exploratory_model/anatomical` and ictal/interictal, sleep/awake classification tasks in `omni_ieeg/exploratory_model/ictal_sleep`. It contains very similar structure as in the channel-level model. 
Please note that for anatomical location classification, we have provided the anatomical mapping file in the dataset's derivatives folder. For the ictal/interictal, sleep/awake classification, we have provided the split file in this repo, under `omni_ieeg/exploratory_model/ictal_sleep/`.









