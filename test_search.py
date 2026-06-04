import requests
from bs4 import BeautifulSoup

def _web_search(query: str):
    url = f"https://html.duckduckgo.com/html/?q={query}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    try:
        response = requests.get(url, headers=headers, timeout=10)
        print(f"Status: {response.status_code}")
        if response.status_code != 200:
            return []
        
        soup = BeautifulSoup(response.text, "html.parser")
        results = []
        for link in soup.find_all("a", class_="result__a", limit=3):
            results.append({
                "title": link.text.strip(),
                "url": link["href"]
            })
        return results
    except Exception as e:
        print(f"Search error: {e}")
        return []

def _get_page_content(url: str) -> str:
    """Scrape a page and return clean text."""
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r = requests.get(url, headers=headers, timeout=5)
        soup = BeautifulSoup(r.text, "html.parser")
        for script in soup(["script", "style"]):
            script.decompose()
        text = soup.get_text()
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        clean_text = '\n'.join(chunk for chunk in chunks if chunk)
        return clean_text[:800] # Stay within small context limits
    except Exception as e:
        print(f"Scrape error for {url}: {e}")
        return ""

if __name__ == "__main__":
    query = "What is the weather like in ballwin missouri?"
    results = _web_search(query)
    print(f"Results: {results}")
    if results:
        content = _get_page_content(results[0]["url"])
        print(f"Content: {content}")
