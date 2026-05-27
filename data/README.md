# Data in our Project - Hong Wei Chen

This file explains the data locations for our project.

We use the [311 Service Requests from 2020 to Present](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9/about_data) from  NYC OpenData for our data.

Our datasets(.csv files) lives in this [Google Drive folder](https://drive.google.com/drive/u/2/folders/1Fhd7nGYGOwl89JlzSIl5Y52hLlrj6OYm).

The files 
- ```data.csv```
- ```311_Service_Requests_01012024_01152024.csv```
- ```311_Service_Requests_01012025_02152025.csv```

belong to the ```data/raw``` folder. These files are the samples we took from the original dataset, which are untouched. 
```data.csv``` is a smaller sample of Jan 1 2025. 
```311_Service_Requests_01012024_01152024.csv``` is data from Jan 1, 2024 to Jan 15, 2024.
 ```311_Service_Requests_01012025_02152025.csv``` is data from Jan 1, 2025 to Feb 15, 2025. 

The file ```src/resolvenyc/data/make_dataset.py``` is responsible for creating our train and test sets. The datasets this file produces will all be in the folder ```data/processed```.
- ```make_trainset()``` makes the training set from raw data. 80k samples. creates ```train_data.csv```
- ```make_testset()``` makes the test set from raw data. 20k samples. creates ```test_data.csv```
- ```make_labeled_data()``` labels both train and test data with the same buckets. creates ```train_labeled.csv``` and ```test_labeled.csv```. assumes both ```make_trainset()``` and ```make_testset()``` were already called beforehand.
- ```make_tercile_base()``` simply creates the sets that the text-only DistilBERT model will use. creates ```distilbert_train.csv``` and ```distilbert_test.csv```. assumes ```make_labeled_data()``` was called beforehand.
- ```make_multimodal()``` creates the set that the full multimodal model will use. creates ```multimodal_train.csv``` and ```multimodal_test.csv```. assumes ```make_labeled_data()``` was called beforehand.