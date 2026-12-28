# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

This model was developed by Valerie Hathcoat in December 2026 as part of the Udacity Deploying a Scalable ML Pipeline with FastAPI project. 

The model is a supervised machine learning classification model that uses a Random Forest Classifier to predict whether an individual's annual income is greater than $50,000 based on demographic, educational, and employment characteristics. 

The model was implemented using Python 3.10 and scikit-learn 1.5.1. The Random Forest Classifier was configured with 100 decision trees, a random state of 42 for reproducibility, and n_jobs=-1 to utilize all available processor cores. All remaining hyperparameters were retained at their default values. 

Categorical features were transformed using OneHotEncoder, and the target variable was encoded using LabelBinarizer. The trained model and fitted feature encoder were serialized using Python's pickle module for subsequent inference and API deployment. 

## Intended Use

The intended purpose of this model is to predict whether an individual's annual income is greater than $50,000 or less than or equal to $50,000 based on demographic, educational, and employment characteristics. 

The model was developed primarily for educational and research purposes to demonstrate the development, evaluation, and deployment of a machine learning classification pipeline using FastAPI. Intended users include students, data analysts, data scientists, and machine learning practitioners. 

The model may be used to explore relationships between socioeconomic characteristics and income classifications and to demonstrate machine learning inference through an API. 

The model is not intended to be used for consequential decision-making, including employment screening, lending decisions, insurance eligibility, or determining an individual's eligibility for financial assistance. Additional validation and fairness assessments would be necessary before considering any real-world application. 

## Training Data

The model was trained using the Census Income dataset provided with the Udacity project in the data/census.csv file. The original dataset contains 32,561 observations and 15 variables, consisting of six numerical features, eight categorical features, and one binary target variable representing annual income classification.

The dataset was divided into training and testing subsets using an 80/20 stratified train-test split with a random state of 42. The resulting training dataset contains 26,048 observations. Stratification was used to preserve the original distribution of income classifications, with approximately 76% of observations representing annual incomes of $50,000 or less and 24% representing annual incomes greater than $50,000. 

Exploratory data analysis identified no null values, although unknown categorical values represented by question marks were present in the workclass, occupation, and native-country features. These values were retained as distinct categories. Additionally, 24 duplicate records were identified in the original dataset and retained during model development. 

Categorical features were transformed using OneHotEncoder with handle_unknown="ignore", while numerical features were retained without scaling. The target variable was transformed using LabelBinarizer. Both preprocessing components were fitted exclusively on the training dataset to prevent preprocessing-related data leakage. 

## Evaluation Data

The model was evaluated using a held-out test dataset containing 6,513 observations, representing 20% of the original Census Income dataset. The test dataset was generated using a stratified train-test split with a random state of 42 to maintain a representative distribution of the target variable. 

The evaluation dataset underwent the same preprocessing procedures as the training dataset. However, the OneHotEncoder and LabelBinarizer fitted on the training dataset were reused to transform the evaluation data without refitting either component. The evaluation dataset was not used during model training. 

Model performance was assessed at both the overall dataset level and across individual categorical slices. A total of 101 categorical slices were evaluated across eight categorical features: workclass, education, marital-status, occupation, relationship, race, sex, and native-country.

The categorical slice analysis was conducted to identify potential differences in model performance across demographic, educational, and employment groups. The number of observations within each slice was recorded alongside the corresponding performance metrics to support interpretation of the results. 

## Metrics

Model performance was evaluated using precision, recall, and F1 score, with annual income greater than $50,000 designated as the positive classification. 

Precision measures the proportion of predicted positive classifications that are correctly identified. Recall measures the proportion of actual positive classifications that are correctly identified by the model. The F1 score represents the harmonic mean of precision and recall, assigning equal importance to both metrics.

These metrics were selected because of the imbalanced distribution of income classifications within the dataset. 

### Overall Model Performance

The model achieved the following performance metrics on the held-out test dataset of 6,513 observations: 

| Metric | Score |
|---|---:|
| Precision | 0.7327 |
| Recall | 0.6397 |
| F1 Score | 0.6830 |

The results indicate that approximately 73.27% of predicted positive classifications were correct, while the model successfully identified 63.97% of individuals belonging to the positive income classification. The overall F1 score of 0.6830 reflects the balance between precision and recall. 

The categorical slice results demonstrate variation in model performance across different population groups. Individuals with incorporated self-employment (F1: 0.7686) and bachelor's degrees (F1: 0.7598) demonstrated higher F1 scores than the overall model (F1: 0.06830), while individuals with unknown employment classificatios (F1: 0.5000) and a tenth-grade education (F1: 0.3333) demonstrated lower F1 scores. 

Complete categorical slice performance results, including observation counts, precision, recall, and F1 scores, are available in the slice_output.txt file within the project repository. 

## Ethical Considerations

The Census Income dataset contains sensitive demographic characteristics, including age, race, sex, and native country, which may introduce bias into model predictions. Historical socioeconomic inequalities, class imbalance, and unequal demographic representation may contribute to disparities in model performance. Although categorical slice analysis was conducted to identify performance differences, it does not constitute a comprehensive fairness assessment. 

The model is intended for educational and research purposes and should not be used for consequential decisions involving employment, lending, insurance, or financial assistance. Appropriate privacy safeguards, additional fairness assessments, and bias mitigation strategies are recommended before considering real-world applications. 

## Caveats and Recommendations

This model is limited by the age of the Census Income dataset, class imbalance, missing categorical information, and underrepresentation of certain population groups. Additionally, duplicate records were retained, introducing the potential for data leakage between the training and evaluation datasets. Performance metrics for categorical slices with small sample sizes should be interpreted cautiously. 

Additionally, the use of zero_division=1 when calculating performance metrics may produce misleadingly high scores for categorical slices with undefined metrics. 

Future improvements may include evaluating duplicate records, incorporating more recent and representative data, performing cross-validation, optimizing model hyperparameters, and conducting additional fairness assessments. Independent validation is recommended to assess model generalizability before considering real-world applications. 
