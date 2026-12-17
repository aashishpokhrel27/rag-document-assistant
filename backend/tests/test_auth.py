def test_register_then_login(client):
    register = client.post(
        "/auth/register",
        json={
            "username": "aashish",
            "email": "aashish@example.com",
            "password": "secret123",
        },
    )
    assert register.status_code == 201
    assert register.json()["username"] == "aashish"

    login = client.post(
        "/auth/login", data={"username": "aashish", "password": "secret123"}
    )
    assert login.status_code == 200
    token = login.json()["access_token"]
    assert token

    me = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["username"] == "aashish"


def test_login_wrong_password(client, registered_user):
    response = client.post(
        "/auth/login",
        data={"username": registered_user["username"], "password": "wrong-password"},
    )
    assert response.status_code == 401


def test_register_duplicate_username(client, registered_user):
    response = client.post(
        "/auth/register",
        json={
            "username": registered_user["username"],
            "email": "other@example.com",
            "password": "secret123",
        },
    )
    assert response.status_code == 400


def test_me_without_token(client):
    response = client.get("/auth/me")
    assert response.status_code == 401
