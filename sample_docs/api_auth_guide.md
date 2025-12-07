# API Authentication Guide

## Tổng quan

Document này hướng dẫn cách xác thực API cho hệ thống nội bộ.

## Authentication Flow

```mermaid
sequenceDiagram
    participant Client
    participant Gateway
    participant AuthService
    participant Database
    
    Client->>Gateway: POST /auth/login
    Gateway->>AuthService: Validate credentials
    AuthService->>Database: Check user
    Database-->>AuthService: User data
    AuthService-->>Gateway: JWT Token
    Gateway-->>Client: Access Token + Refresh Token
```

## Endpoints

### 1. Login

```http
POST /api/v1/auth/login
Content-Type: application/json

{
    "username": "user@company.com",
    "password": "secure_password"
}
```

**Response:**
```json
{
    "access_token": "eyJhbGciOiJIUzI1NiIs...",
    "refresh_token": "eyJhbGciOiJIUzI1NiIs...",
    "expires_in": 3600
}
```

### 2. Refresh Token

```http
POST /api/v1/auth/refresh
Authorization: Bearer {refresh_token}
```

## Error Codes

| Code | Message | Description |
|------|---------|-------------|
| 401 | Unauthorized | Invalid credentials |
| 403 | Forbidden | Token expired |
| 429 | Too Many Requests | Rate limit exceeded |

## Best Practices

1. **Token Storage**: Lưu token trong secure storage, không lưu trong localStorage
2. **Token Refresh**: Tự động refresh trước khi token hết hạn 5 phút
3. **Logout**: Gọi API logout để invalidate token phía server

## Code Example (Python)

```python
import requests

class APIClient:
    def __init__(self, base_url: str):
        self.base_url = base_url
        self.access_token = None
        
    def login(self, username: str, password: str):
        response = requests.post(
            f"{self.base_url}/auth/login",
            json={"username": username, "password": password}
        )
        data = response.json()
        self.access_token = data["access_token"]
        return data
    
    def get_headers(self):
        return {"Authorization": f"Bearer {self.access_token}"}
```

## Lưu ý cho Developer

- Sử dụng HTTPS cho tất cả API calls
- Không log access token
- Implement retry logic với exponential backoff
