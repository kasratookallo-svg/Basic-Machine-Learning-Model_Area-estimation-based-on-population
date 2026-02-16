# 1. Initialization (init_db)

Connects to countries.sqlite3.
The countries table with the specified schema, using name as the primary key, is created.

# 2. Data Loading (load_csv_to_db)

Reads data from countries.csv into a Pandas DataFrame.
Iterates through the DataFrame rows and inserts them into the countries table.
Crucially, it uses ON CONFLICT(name) DO UPDATE SET... which means if a country already exists, its data will be updated instead of causing an error. It explicitly casts population to int and area to float.

# 3. Model Training (train_model)

Reads all data from the countries table into a DataFrame.
Data Cleaning: Drops any rows where population or area is missing (dropna).
Feature Transformation: It applies a logarithmic transformation to both the feature (Population) and the target (Area), which is a common practice when dealing with variables that span several orders of magnitude (like population and area).
X = np.log(df_train["population"].values).reshape(-1, 1)
y = np.log(df_train["area"].values)
## Splitting & Training: Splits the data (80% train, 20% test) and fits a LinearRegression model.
Evaluation: Prints the model’s performance using the R-squared score on the test set and the Mean Absolute Error (MAE) after transforming the predictions back to the original scale using the exponential function (exp).

# 4. Prediction (predict_area)

Takes the trained model and a specific population number.
Applies the same log transformation to the input population: log_pop = math.log(population).
Predicts the log of the area: log_area_pred = model.predict(...).
Transforms the result back to the original scale to get the area estimate: np.exp(log_area_pred).

# 5. Main Execution (main)

Orchestrates the flow: initialize DB, load data, train model, and run a single example prediction.
It closes the database connection at the end.
