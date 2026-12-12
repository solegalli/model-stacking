"""Functions to load the datasets of the Model Stacking course."""

import io
import urllib.request
import zipfile

import pandas as pd

DIABETES_URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"


def _diagnosis_group(code):
    """Map an ICD-9 code to the disease groups used by the authors of the dataset."""
    if pd.isna(code):
        return "Missing"
    # codes starting with V or E are external causes and visits for other reasons
    if code.startswith(("V", "E")):
        return "Other"
    code = float(code)
    if 390 <= code <= 459 or int(code) == 785:
        return "Circulatory"
    if 460 <= code <= 519 or int(code) == 786:
        return "Respiratory"
    if 520 <= code <= 579 or int(code) == 787:
        return "Digestive"
    if int(code) == 250:
        return "Diabetes"
    if 800 <= code <= 999:
        return "Injury"
    if 710 <= code <= 739:
        return "Musculoskeletal"
    if 580 <= code <= 629 or int(code) == 788:
        return "Genitourinary"
    if 140 <= code <= 239:
        return "Neoplasms"
    return "Other"


def load_diabetes_readmission():
    """Load the Diabetes 130-US Hospitals dataset, ready for modelling.

    The target is whether the patient was readmitted to the hospital within
    30 days of being discharged. The data is downloaded from the UCI Machine
    Learning Repository and prepared as follows:

    - keep only the first admission of each patient;
    - remove the patients who died or were discharged to a hospice;
    - remove the identifiers, weight, payer code and the constant medications;
    - group the diagnosis codes into disease groups;
    - replace the age intervals by their middle point;
    - group categories present in less than 1% of the patients and one-hot
      encode the categorical variables.

    Dataset: Diabetes 130-US Hospitals for Years 1999-2008, licensed under
    CC BY 4.0. Strack et al. (2014), BioMed Research International.
    https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008

    Returns
    -------
    X : pandas.DataFrame of shape (69973, 110)
        The input features.
    y : pandas.Series of shape (69973,)
        1 if the patient was readmitted within 30 days, 0 otherwise.
    """
    with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(DIABETES_URL).read())) as z:
        # missing values are coded as ?
        df = pd.read_csv(z.open("diabetic_data.csv"), na_values="?", low_memory=False)

    # keep the first admission of each patient
    df = df.sort_values("encounter_id").drop_duplicates(subset="patient_nbr", keep="first")

    # remove patients who died or went to a hospice: they cannot be readmitted
    df = df[~df["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]

    y = (df.pop("readmitted") == "<30").astype(int).rename("readmitted")

    df = df.drop(columns=["encounter_id", "patient_nbr", "weight", "payer_code", "examide", "citoglipton"])

    for var in ["diag_1", "diag_2", "diag_3"]:
        df[var] = df[var].map(_diagnosis_group)

    # age intervals like [70-80) become 75
    df["age"] = df["age"].str.extract(r"\[(\d+)-", expand=False).astype(int) + 5

    # these ids are categories stored as integers
    codes = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
    df[codes] = df[codes].astype(str)

    categorical = df.select_dtypes(exclude="number").columns
    df[categorical] = df[categorical].fillna("Missing")

    for var in categorical:
        frequency = df[var].value_counts(normalize=True)
        frequent = frequency[frequency >= 0.01].index
        df[var] = df[var].where(df[var].isin(frequent), "Rare")

    X = pd.get_dummies(df, columns=categorical, drop_first=True, dtype=int)

    return X.reset_index(drop=True), y.reset_index(drop=True)


APARTMENT_RENT_URL = "https://archive.ics.uci.edu/static/public/555/data.csv"


def load_apartment_rent():
    """Load the Apartment for Rent Classified dataset, ready for modelling.

    The target is the monthly rent of the apartment, in dollars. The data is
    downloaded from the UCI Machine Learning Repository and prepared as follows:

    - remove the identifier, the date, the free text, the city and the
      variables that are constant or repeat the price;
    - turn the numerical variables stored as strings into numbers;
    - remove the ads with missing values in the numerical variables and
      those with rents above 10,000 dollars;
    - keep only whether pets are allowed, and turn the amenities into one
      binary variable per amenity;
    - group categories present in less than 1% of the ads and one-hot encode
      the categorical variables.

    Dataset: Apartment for Rent Classified, licensed under CC BY 4.0.
    https://archive.ics.uci.edu/dataset/555/apartment+for+rent+classified

    Returns
    -------
    X : pandas.DataFrame of shape (99537, 59)
        The input features.
    y : pandas.Series of shape (99537,)
        The monthly rent in dollars.
    """
    df = pd.read_csv(APARTMENT_RENT_URL, low_memory=False)

    df = df.drop(
        columns=["id", "time", "currency", "price_type", "price_display", "title", "body", "address", "cityname"]
    )

    # a few ads have text in numerical variables
    numerical = ["price", "square_feet", "bedrooms", "bathrooms", "latitude", "longitude"]
    for var in numerical:
        df[var] = pd.to_numeric(df[var], errors="coerce")

    df = df.dropna(subset=numerical)
    df = df[df["price"] <= 10_000]

    df["pets_allowed"] = df["pets_allowed"].notna().map({True: "Yes", False: "Not specified"})

    # one binary variable per amenity
    amenities = df.pop("amenities").fillna("").str.split(",")
    amenities = amenities.apply(lambda x: [item.strip() for item in x if item.strip()])
    amenities = pd.get_dummies(amenities.explode()).groupby(level=0).max().astype(int)
    amenities.columns = [f"amenity_{name}" for name in amenities.columns]
    df = df.join(amenities).fillna({name: 0 for name in amenities.columns})
    df[amenities.columns] = df[amenities.columns].astype(int)

    categorical = df.select_dtypes(exclude="number").columns
    df[categorical] = df[categorical].fillna("Missing")

    for var in categorical:
        frequency = df[var].value_counts(normalize=True)
        frequent = frequency[frequency >= 0.01].index
        df[var] = df[var].where(df[var].isin(frequent), "Rare")

    df = pd.get_dummies(df, columns=categorical, drop_first=True, dtype=int)

    y = df.pop("price")

    return df.reset_index(drop=True), y.reset_index(drop=True)
