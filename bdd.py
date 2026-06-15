import sqlite3
import base64
import pickle
from cryptography.fernet import Fernet

def create_db():
    sql_cmd = """
CREATE TABLE IF NOT EXISTS Person
(
    ID INTEGER PRIMARY KEY AUTOINCREMENT,
    Name TEXT
);

CREATE TABLE IF NOT EXISTS Embedding
(
    PersonID INTEGER REFERENCES Person (ID) NOT NULL,
    Data BLOB NOT NULL,
    Picture BLOB
);

CREATE TABLE IF NOT EXISTS WatchList
(
    PersonID INTEGER PRIMARY KEY REFERENCES Person (ID)
);
"""
    CUR.executescript(sql_cmd)
    CON.commit()

#################################################

KEY = base64.b64encode(b'password_32_bytes_______________')

FERNET_CRYPT = Fernet(KEY)
def encrypt_obj(obj):
    return FERNET_CRYPT.encrypt(pickle.dumps(obj))
def decrypt_obj(obj):
    return pickle.loads(FERNET_CRYPT.decrypt(obj))

#################################################

def create_person(name):
    CUR.execute(
        "INSERT INTO Person (Name) VALUES (?);",
        (name,)
    )
    out = CUR.lastrowid
    CON.commit()
    return out

def delete_person(ID):
    CUR.execute(
        "DELETE FROM Person WHERE ID = ?;",
        (ID,)
    )
    CON.commit()

def get_person_name(ID):
    vals = CUR.execute(
        "SELECT Name From Person WHERE ID = ?;",
        (ID,)
    ).fetchall()
    assert len(vals) == 1
    return vals[0][0]

def get_known_people():
    vals = CUR.execute(
        "SELECT ID, Name From Person WHERE Name IS NOT NULL;",
    ).fetchall()
    return vals

def get_embeddings():
    vals = CUR.execute(
        "SELECT PersonID, Data FROM Embedding;"
    ).fetchall()
    return [(x[0], decrypt_obj(x[1])) for x in vals]

def get_unrecognized_people():
    vals = CUR.execute("""
SELECT PersonID, Picture
FROM Embedding JOIN Person ON PersonID = ID
WHERE Name IS NULL AND Picture IS NOT NULL;
""").fetchall()
    return [(x[0], decrypt_obj(x[1])) for x in vals]

def add_embedding(ID, data, picture = None):
    CUR.execute(
        "INSERT INTO Embedding (PersonID, Data, Picture) VALUES (?, ?, ?);",
        (
            ID,
            encrypt_obj(data),
            None if picture is None else encrypt_obj(picture)
        )
    )
    CON.commit()

# set the name of a person and delete pictures
def classify_with_name(ID, name):
    CUR.execute(
        "UPDATE Person SET Name = ? WHERE ID = ?",
        (name, ID)
    )
    CUR.execute(
        "UPDATE Embedding SET Picture = NULL WHERE PersonID = ?",
        (ID,)
    )
    CON.commit()

# merge the two ids, used when a known person is not recognized
def classify_with_id(new_ID, old_ID):
    CUR.execute(
        "UPDATE Embedding SET PersonID = ?, Picture = NULL WHERE PersonID = ?",
        (old_ID, new_ID)
    )
    CUR.execute(
        "UPDATE WatchList SET PersonID = ? WHERE PersonID = ?",
        (old_ID, new_ID)
    )
    CUR.execute(
        "DELETE FROM Person WHERE ID = ?",
        (new_ID,)
    )
    CON.commit()

def get_embeddings_from_id(claimed_id):

    vals = CUR.execute(
        "SELECT Data FROM Embedding WHERE PersonID = ?;",
        (claimed_id,)
    ).fetchall()

    embeddings = [decrypt_obj(x[0]) for x in vals]
    return embeddings

#################################################

def get_watchlist():
    return CUR.execute(
        "SELECT PersonID, Name FROM WatchList JOIN Person ON ID = PersonID;"
    ).fetchall()

def add_to_watchlist(ID):
    try:
        CUR.execute(
            "INSERT INTO WatchList (PersonID) VALUES (?);",
            (ID,)
        )
        CON.commit()
    except sqlite3.IntegrityError:
        pass

def del_from_watchlist(ID):
    CUR.execute(
        "DELETE FROM WatchList WHERE PersonID = ?;",
        (ID,)
    )
    CON.commit()

#################################################

CON = sqlite3.connect("./DB.sqlite3")
CUR = CON.cursor()
create_db()
