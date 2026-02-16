# Made by Kasra Tookallo
# In the year 2026
#-------------------------------------------------------------------------------------------------
"""
 Retrieve all country information from the Scrapethissite website and store it in a chosen database.
Then, using the population of the country, try to estimate the area of the country.

 Note: Due to the limited data, the predictions may not be accurate,
so only the implementation steps for the prediction model are of concern.
"""
#-------------------------------------------------------------------------------------------------
import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
import math

DB_PATH = "countries.sqlite3"
CSV_PATH = "countries.csv"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS countries (
            name TEXT PRIMARY KEY,
            capital TEXT,
            population INTEGER,
            area REAL
        )
    """)
    conn.commit()
    return conn

def load_csv_to_db(conn):
    df = pd.read_csv(CSV_PATH)
    with conn:
        for _, row in df.iterrows():
            conn.execute("""
                INSERT INTO countries (name, capital, population, area)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    capital=excluded.capital,
                    population=excluded.population,
                    area=excluded.area
            """, (row["name"], row["capital"], int(row["population"]), float(row["area"])))
    conn.commit()

def train_model(conn):
    df = pd.read_sql_query("SELECT * FROM countries", conn)
    df_train = df.dropna(subset=["population", "area"])
    X = np.log(df_train["population"].values).reshape(-1, 1)
    y = np.log(df_train["area"].values)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("R^2:", r2_score(y_test, y_pred))
    print("MAE:", mean_absolute_error(np.exp(y_test), np.exp(y_pred)))
    return model

def predict_area(model, population):
    log_pop = math.log(population)
    log_area_pred = model.predict(np.array([[log_pop]]))[0]
    return float(np.exp(log_area_pred))

def main():
    conn = init_db()
    load_csv_to_db(conn)
    model = train_model(conn)

    example_population = 50_000_000
    area_estimate = predict_area(model, example_population)
    print(f"Estimated area for population {example_population:,}: {area_estimate:,.2f} sq km")

    conn.close()

if __name__ == "__main__":
    main()