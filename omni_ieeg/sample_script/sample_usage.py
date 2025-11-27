import sys
import os
# append parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omni_ieeg.dataloader.datafilter import DataFilter
from omni_ieeg.utils.utils_edf import concate_edf
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_folder", type=str, required=True)
    args = parser.parse_args()
    dataset_folder = args.dataset_folder
    data_filter = DataFilter(dataset_folder)

    # we want patient that has outcome, edf that is non-ictal, and has both soz and resection channels
    filtered_dataset = data_filter.apply_filters(
        patient_filter=DataFilter.has_annotation_filter(),
        edf_filter=DataFilter.non_ictal_filter(),
    )
    datasets = filtered_dataset.get_datasets() ## get all unique datasets
    for dataset in datasets:
        patients = filtered_dataset.get_patients(dataset) # get all patients in the dataset
        test_patient = patients[0] # get the first patient
        edf_files = filtered_dataset.get_edfs_by_patient(test_patient) # get all edf files for the patient
        target_edf = edf_files[0] # get the first edf file
        channel_df = filtered_dataset.get_channels_for_edf(target_edf) # get the channel information and annotationfor the edf file
        print(f"Number of channels for {target_edf}: {len(channel_df)}")