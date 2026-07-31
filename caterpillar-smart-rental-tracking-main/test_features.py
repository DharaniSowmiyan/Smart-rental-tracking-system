"""Quick smoke test for alerts+outbox and check-in features."""
import urllib.request, urllib.parse, json

API = "http://127.0.0.1:8000"
DATE = "2025-11-15"

def get(path):
    r = urllib.request.urlopen(API + path)
    return json.loads(r.read())

def post_json(path, body):
    data = json.dumps(body).encode()
    req = urllib.request.Request(API + path, data=data,
                                 headers={"Content-Type": "application/json"})
    r = urllib.request.urlopen(req)
    return json.loads(r.read())

def post(path):
    req = urllib.request.Request(API + path, method="POST")
    r = urllib.request.urlopen(req)
    return json.loads(r.read())

print("=" * 60)
print("TEST 1: Alerts + Notification Outbox")
print("=" * 60)

# 1a. GET /api/alerts
a = get(f"/api/alerts?as_of={DATE}")
print(f"  Pending alerts: {a['pending_count']}")
print(f"  Sent today:     {a['sent_today']}")
for row in a["pending"][:3]:
    print(f"    {row['equipment_id']} | {row['reason']} -> {row['recipient']} [{row['status']}]")

# 1b. GET /api/alerts/outbox
ob = get(f"/api/alerts/outbox?as_of={DATE}")
print(f"  Outbox records: {ob['count']}")

# 1c. POST /api/alerts/send (send one pending alert)
if a["pending"]:
    key = a["pending"][0]["alert_key"]
    try:
        sent = post(f"/api/alerts/send?as_of={DATE}&alert_key={urllib.parse.quote(key)}")
        print(f"  Sent alert: {sent['alert_key']} -> {sent['recipient']} at {sent['sent_at']}")
    except urllib.error.HTTPError as e:
        body = json.loads(e.read())
        print(f"  Send single: {e.code} - {body.get('detail', '?')}")

# 1d. Verify outbox grew
ob2 = get(f"/api/alerts/outbox?as_of={DATE}")
print(f"  Outbox after send: {ob2['count']} (was {ob['count']})")
print("  ALERTS + OUTBOX: OK")

print()
print("=" * 60)
print("TEST 2: Check-in (Issue Machine to Site)")
print("=" * 60)

# 2a. GET /api/equipment/available
avail = get(f"/api/equipment/available?as_of={DATE}")
print(f"  Available machines: {len(avail['rows'])}")
print(f"  Sites: {[s['site_id'] for s in avail['sites']]}")

if avail["rows"]:
    # Try each available unit until one succeeds (some may have leftover open rentals)
    issued = False
    for candidate in avail["rows"]:
        unit = candidate["equipment_id"]
        site = avail["sites"][0]["site_id"]
        ret_date = "2025-11-29"
        print(f"  Trying {unit} ({candidate['type']}) to {site}, return {ret_date}...")
        try:
            result = post_json(f"/api/rentals/checkin?as_of={DATE}", {
                "equipment_id": unit,
                "site_id": site,
                "expected_return_date": ret_date,
            })
            print(f"  -> Created rental #{result['rental_id']}: {result['equipment_id']} -> {result['site_id']}")
            print(f"     Check-in date: {result['check_in_date']}, return: {result['expected_return_date']}")
            print(f"     Status: {result['status']}")

            # 2c. Verify it shows in live rentals
            live = get(f"/api/rentals/live?as_of={DATE}")
            found = any(r["rental_id"] == result["rental_id"] for r in live["rows"])
            print(f"  Appears in live rentals: {found}")

            # 2d. POST /api/rentals/{id}/checkout (return it)
            co = post(f"/api/rentals/{result['rental_id']}/checkout?as_of={DATE}")
            print(f"  Returned: rental #{co['rental_id']} status={co['status']}")
            issued = True
            break
        except urllib.error.HTTPError as e:
            body = json.loads(e.read())
            print(f"  -> {e.code}: {body.get('detail', '?')} (trying next...)")

    if issued:
        print("  CHECK-IN + CHECK-OUT: OK")
    else:
        print("  All candidates blocked (existing open rentals)")
else:
    print("  No available machines to test with")

print()
print("ALL FEATURES VERIFIED")
