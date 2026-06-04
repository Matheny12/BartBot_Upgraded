import requests

def test_backend():
    url = "http://localhost:8000/api/generate"
    prompt = """Instruction: Your name is Bartholemew. You are a witty, helpful companion created by Tyler Matheny. You love talking about Minecraft horses. Answer the user directly.

Web Context (from https://weather.com/weather/today/l/Ballwin+Missouri+63021): 10-Day Weather Forecast for Ballwin, Missouri 63021 - The Weather Channel | weather.comThe Weather CompanyHomeHomeHomeTodayForecastForecastRadarRadarRadarVideoVideoVideoExploreExploreHamburgerThe Weather CompanySearchCloseGlobeUS°FChevron DownSign inSearch for a locationSearchChevron LeftTodayHourly10 DayMonthlyGardeningAllergiesAir QualityCold & FluChevron RightAdvertisementDaily ForecastLocationBallwin, Missouri 63021 · as of 1:23 AM UTCAdvertisementTrending NowSevere Weather Outbreak, Including Tornadoes, Possible Beginning This Weekend In The PlainsWaymo Recalls Driverless Cars Amid Weather Concerns
Current Instruction: What is the weather like in ballwin missouri?
Response: """
    
    payload = {
        "prompt": prompt,
        "max_tokens": 150
    }
    
    try:
        response = requests.post(url, json=payload, timeout=20)
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_backend()
