from app import app, load_model_and_data

# Ensure data and artifacts are loaded similar to app startup
load_model_and_data()

# Create a test request context to call the predict_page view function
with app.test_client() as c:
    # Set a session as logged-in
    with c.session_transaction() as sess:
        sess['user'] = 'test@example.com'
        sess['username'] = 'TestUser'
    # Prepare form data similar to the predict form
    data = {
        'area_type': 'Super built-up  Area',
        'location': 'MG Road',
        'size': '2 BHK',
        'total_sqft': '1000',
        'bath': '2',
        'balcony': '1',
        'availability': 'Ready To Move'
    }
    resp = c.post('/predict', data=data, follow_redirects=False)
    print('Status code:', resp.status_code)
    print('Location header (if redirect):', resp.headers.get('Location'))
    if resp.status_code == 302:
        # follow manually
        resp2 = c.get(resp.headers.get('Location'))
        print('Followed redirect status:', resp2.status_code)
        print('Contains "Best Model"?' , b'Best Model' in resp2.data)
        print('Response length:', len(resp2.data))
        print(resp2.data.decode('utf-8')[:6000])
    else:
        print('Contains "Best Model"?' , b'Best Model' in resp.data)
        print('Response length:', len(resp.data))
        print(resp.data.decode('utf-8')[:6000])
