"""Exercise the actual page with a local stub for every network dependency."""
from pathlib import Path
from playwright.sync_api import expect, sync_playwright

ORIGIN = "https://atlas.test"
MODEL = """
export const env = {backends:{onnx:{wasm:{}}}};
export async function pipeline() { return async () => ({data:[1,0]}); }
"""


def check(browser, width):
    page = browser.new_page(offline=True, viewport={"width": width, "height": 860})
    page.set_default_timeout(5500)
    errors, searches = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))

    def intercept(route):
        url = route.request.url
        if url == ORIGIN + "/semantic":
            route.fulfill(path=Path(__file__).parent / "app/semantic-ui.html")
        elif url == ORIGIN + "/health":
            route.fulfill(json={"database": {"documents": 8, "dimensions": 384}})
        elif url.startswith("https://cdn.jsdelivr.net/npm/@xenova/transformers@"):
            route.fulfill(body=MODEL, content_type="text/javascript",
                          headers={"Access-Control-Allow-Origin": "*"})
        elif url == ORIGIN + "/query":
            searches.append(route)
        else:
            route.abort()

    page.route("**/*", intercept)
    page.goto(ORIGIN + "/semantic")
    page.locator("#load-model").click()
    button = page.locator("#search")
    results = page.locator("#results")
    row = {"title": "Test", "content": "Fictional passage.", "topic": "Test", "score": 0.9}

    def submit():
        expect(button).to_be_enabled()
        with page.expect_request(ORIGIN + "/query"):
            button.press("Enter")
        expect(button).to_be_disabled()
        assert len(searches) == 1
        return searches.pop()

    first = submit()
    page.get_by_text("Handle update conflicts", exact=True).click()
    first.fulfill(json={"citations": [row]})
    expect(button).to_be_enabled()
    expect(results).to_be_empty()
    retry = submit()
    assert retry.request.post_data_json["question"] == page.input_value("#question")
    retry.fulfill(status=503)
    expect(page.locator("#query-status")).to_contain_text("Retrieval failed")
    submit().fulfill(json={"citations": [row]})
    expect(results).to_contain_text(row["content"])
    page.fill("#question", "Another question")
    expect(results).to_be_empty()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors
    page.close()
    print(width, "passed stale reply, retry, clearing and layout")


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        for width in (320, 390, 1280):
            check(browser, width)
        browser.close()
