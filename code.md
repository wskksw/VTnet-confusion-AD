1. Cell 0 - Setup
Removed the chdir to DATASET_ROOT to avoid directory confusion
Added PROJECT_ROOT variable for reference
Kept the path patching mechanism for backward compatibility
2. Cell 5 - st_pickle_loader function
Updated scanpath image path from hardcoded Windows path to:
3. Cell 6 - Pupil Calibration cross_validate
Updated dataset paths from ../dataset/augmented/... to ./dataset/augmented/...
Updated pickle file path to use DATASET_ROOT
Changed paths: train2_full, val2_full, test2_full
4. Cell 7 - Pupil Calibration Training
Updated confused/not_confused paths to use DATASET_ROOT instead of Windows paths
5. Cell 10 - Cookie Theft cross_validate
Similar updates for cookie theft task
Changed paths: train_cookie_theft_full, val_cookie_theft_full, test_cookie_theft_full
6. Cell 11 - Cookie Theft Training
Updated confused/not_confused paths
7. Cell 14 - Reading cross_validate
Similar updates for reading task
Changed paths: train_reading_full, val_reading_full, test_reading_full
8. Cell 15 - Reading Training
Updated confused/not_confused paths