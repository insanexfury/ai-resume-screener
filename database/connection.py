import pyodbc
def connect_db():

    conn = pyodbc.connect(

        'DRIVER={SQL Server};'
        'SERVER=DESKTOP-8FLBRKU;'
        'DATABASE=ResumeScreener;'
        'Trusted_Connection=yes;'
    )

    return conn