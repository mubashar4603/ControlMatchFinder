# Serving the app through ngrok

The project is configured so you can expose the Django app to the internet via [ngrok](https://ngrok.com/).

## 1. Install ngrok

- Download from [ngrok.com/download](https://ngrok.com/download), or  
- With Homebrew: `brew install ngrok`  
- Sign up at [ngrok.com](https://ngrok.com) and run `ngrok config add-authtoken YOUR_TOKEN` once.

## 2. Start Django

From the directory that contains `manage.py` (e.g. `ControlIntelligenceEngine/control_intelligence_engine`):

```bash
python manage.py runserver 0.0.0.0:8000
```

Using `0.0.0.0:8000` lets ngrok reach the server.

## 3. Start ngrok

In a **second terminal**:

```bash
ngrok http 8000
```

You’ll see a line like:

```text
Forwarding   https://abc123.ngrok-free.app -> http://localhost:8000
```

Copy that **https** URL (e.g. `https://abc123.ngrok-free.app`).

## 4. Tell Django the ngrok URL (for forms / file upload)

So CSRF and redirects work under the ngrok host, set the URL and restart Django:

**Option A – same terminal (restart runserver after setting):**

```bash
export NGROK_URL=https://abc123.ngrok-free.app
python manage.py runserver 0.0.0.0:8000
```

**Option B – one-liner:**

```bash
NGROK_URL=https://abc123.ngrok-free.app python manage.py runserver 0.0.0.0:8000
```

Replace `https://abc123.ngrok-free.app` with the URL ngrok shows.

## 5. Open the app

In your browser, open the ngrok URL (e.g. `https://abc123.ngrok-free.app`). You should see the Control Mapper UI. File upload and “Find Best Match” will work over the tunnel.

## If the ngrok URL changes

Each time you restart ngrok (or use a free tier), the host can change. Update `NGROK_URL` to the new URL and restart `runserver` so CSRF stays valid for the new host.

## Optional: fixed subdomain (paid ngrok)

With a reserved ngrok domain you can set it once, e.g.:

```bash
export NGROK_URL=https://your-name.ngrok.io
```

Then you don’t need to change it when restarting ngrok.
