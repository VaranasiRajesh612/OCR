
import re
from urllib.parse import urlparse,urljoin
import ollama
from playwright.sync_api import sync_playwright

from playwright.sync_api import (
    sync_playwright,
    TimeoutError as PlaywrightTimeoutError
)

# The portal URL is the only fixed configuration.
LOGIN_URL = "https://login.gitam.edu/Login.aspx"


def inspect_inputs(page):
    """Discover visible input fields from the live page."""

    return page.locator("input").evaluate_all("""
        elements => elements.map((el, index) => {
            const style = window.getComputedStyle(el);

            const visible = (
                el.getClientRects().length > 0 &&
                style.visibility !== "hidden" &&
                style.display !== "none"
            );

            const labels = Array.from(el.labels || [])
                .map(label => label.innerText)
                .join(" ");

            return {
                index: index,
                type: (el.type || "").toLowerCase(),
                name: el.name || "",
                id: el.id || "",
                placeholder: el.placeholder || "",
                aria: el.getAttribute("aria-label") || "",
                title: el.title || "",
                autocomplete: el.autocomplete || "",
                label: labels,
                visible: visible,
                disabled: el.disabled
            };
        });
    """)


def metadata(field):
    """Combine field attributes for semantic matching."""

    return " ".join([
        field["type"],
        field["name"],
        field["id"],
        field["placeholder"],
        field["aria"],
        field["title"],
        field["autocomplete"],
        field["label"]
    ]).lower()


def find_login_fields(page):
    """Find username, password and CAPTCHA fields dynamically."""

    fields = inspect_inputs(page)

    visible = [
        field for field in fields
        if field["visible"] and not field["disabled"]
    ]

    # Detect password field.
    password_fields = [
        field for field in visible
        if field["type"] == "password"
    ]

    if not password_fields:
        raise RuntimeError("Could not detect password field.")

    password_field = password_fields[0]

    # Detect visible text-like fields.
    text_fields = [
        field for field in visible
        if field["type"] in (
            "", "text", "email", "tel", "number", "search"
        )
    ]

    # Detect CAPTCHA using its attributes and associated labels.
    captcha_fields = [
        field for field in text_fields
        if re.search(
            r"captcha|verification|security|verify|code",
            metadata(field)
        )
    ]

    # Detect username.
    username_fields = [
        field for field in text_fields
        if re.search(
            r"username|user.?id|student.?id|login.?id|"
            r"registration|roll.?number|email",
            metadata(field)
        )
    ]

    username_field = None
    captcha_field = None

    if username_fields:
        username_field = username_fields[0]

    if captcha_fields:
        captcha_field = next(
            (
                field for field in captcha_fields
                if field["index"] !=
                (username_field["index"] if username_field else -1)
            ),
            None
        )

    # Fallback: identify the remaining visible text fields by elimination.
    if username_field is None:
        remaining = [
            field for field in text_fields
            if field["index"] !=
            (captcha_field["index"] if captcha_field else -1)
        ]

        if remaining:
            username_field = remaining[0]

    if captcha_field is None and username_field is not None:
        remaining = [
            field for field in text_fields
            if field["index"] != username_field["index"]
        ]

        if len(remaining) == 1:
            captcha_field = remaining[0]

    if username_field is None or captcha_field is None:
        print("\nDetected visible input fields:")

        for field in visible:
            print({
                key: field[key]
                for key in (
                    "type", "name", "id",
                    "placeholder", "label"
                )
            })

        raise RuntimeError(
            "Could not confidently identify all login fields. "
            "The portal HTML may have changed."
        )

    if len({
        username_field["index"],
        password_field["index"],
        captcha_field["index"]
    }) != 3:
        raise RuntimeError("Login field detection was ambiguous.")

    return username_field, password_field, captcha_field


import re
import ollama
from playwright.sync_api import Page

def extract_text_from_web_images(page: Page, model_name: str = 'glm-ocr') -> str:
    """
    Finds the CAPTCHA image on the active Playwright page, captures its rendered
    pixels, and extracts the text using a local Ollama vision model.
    """
    # Look for images likely to be a CAPTCHA, or fallback to visible <img> tags
    captcha_locator = page.locator(
        "img[id*='captcha' i], img[src*='captcha' i], img[alt*='captcha' i]"
    )

    if captcha_locator.count() > 0:
        target_images = [captcha_locator.first]
    else:
        # Fallback: inspect all visible images on the page, excluding tiny icons/logos
        target_images = []
        for img in page.locator("img:visible").all():
            src = (img.get_attribute("src") or "").lower()
            alt = (img.get_attribute("alt") or "").lower()
            if any(word in src or word in alt for word in ("logo", "icon", "banner")):
                continue
            target_images.append(img)

    extracted_results = []

    for idx, img in enumerate(target_images, start=1):
        try:
            # screenshot() captures the exact CAPTCHA currently displayed in the session
            # without triggering a reload/refresh of the CAPTCHA image
            image_bytes = img.screenshot()

            response = ollama.chat(
                model=model_name,
                messages=[
                    {
                        'role': 'user',
                        'content': (
                            'Read the CAPTCHA characters shown in this image. '
                            'Return ONLY the exact alphanumeric characters with no spaces or extra text.'
                        ),
                        'images': [image_bytes]
                    }
                ],
                options={'temperature': 0}
            )

            raw_text = response['message']['content'].strip()
            # Clean any accidental whitespace or markdown formatting
            clean_text = re.sub(r'[^a-zA-Z0-9]', '', raw_text)

            print(f"[OCR Candidate {idx}]: {clean_text}")
            if clean_text:
                extracted_results.append(clean_text)

        except Exception as e:
            print(f"[OCR Error on image {idx}]: {e}")

    return extracted_results[0] if extracted_results else ""


def find_submit_button(page):
    """Discover the login button dynamically."""

    buttons = page.locator(
        'button, input[type="submit"], '
        'input[type="button"], [role="button"]'
    )

    candidates = buttons.evaluate_all("""
        elements => elements.map((el, index) => {
            const style = window.getComputedStyle(el);

            return {
                index: index,
                visible: (
                    el.getClientRects().length > 0 &&
                    style.display !== "none" &&
                    style.visibility !== "hidden"
                ),
                disabled: el.disabled,
                text: (
                    el.innerText ||
                    el.value ||
                    el.getAttribute("aria-label") ||
                    el.title ||
                    ""
                ).trim()
            };
        });
    """)

    candidates = [
        item for item in candidates
        if item["visible"] and not item["disabled"]
    ]

    matches = [
        item for item in candidates
        if re.search(r"login|log in|sign in|submit",
                     item["text"], re.I)
    ]

    if len(matches) == 1:
        return buttons.nth(matches[0]["index"])

    if len(candidates) == 1:
        return buttons.nth(candidates[0]["index"])

    raise RuntimeError(
        "Could not uniquely identify the login button."
    )



def main():
    username = "2026352346"
    password = "Varanasi@99"
    if not username or not password:
        raise ValueError("Username and password cannot be empty.")

    with sync_playwright() as playwright:

        browser = playwright.chromium.launch(
            headless=False
        )

        page = browser.new_page()

        try:
            print("\nOpening GITAM login portal...")

            page.goto(
                LOGIN_URL,
                wait_until="domcontentloaded",
                timeout=60000
            )

            page.locator("input:visible").first.wait_for(
                state="visible",
                timeout=20000
            )

            print("Discovering login fields...")

            username_field, password_field, captcha_field = (
                find_login_fields(page)
            )

            # Use live DOM element indexes, not hardcoded field names.
            username_input = page.locator("input").nth(
                username_field["index"]
            )

            password_input = page.locator("input").nth(
                password_field["index"]
            )

            captcha_input = page.locator("input").nth(
                captcha_field["index"]
            )

            # Pass the active `page` object, NOT `LOGIN_URL`
            detected_captcha = extract_text_from_web_images(page, model_name='glm-ocr')

            # Fill credentials.
            username_input.fill(username)
            password_input.fill(password)

            print("\nUsername detected and filled.")
            print("Password detected and filled.")

            if detected_captcha:
                print(f"\nAuto-detected CAPTCHA: {detected_captcha}")
                captcha = detected_captcha
            else:
                print("\nLook at the CAPTCHA displayed in Chromium.")
                captcha = input("Enter CAPTCHA exactly as displayed: ").strip()

            if not captcha:
                raise ValueError("CAPTCHA cannot be empty.")

            captcha_input.fill(captcha)

            # Detect login button.
            submit_button = find_submit_button(page)

            print("\nSubmitting login form...")

            portal_host = urlparse(LOGIN_URL).netloc

            def is_login_post(response):
                return (
                    response.request.method == "POST"
                    and response.request.resource_type == "document"
                    and urlparse(response.url).netloc == portal_host
                )

            # Capture the actual POST response.
            with page.expect_response(
                is_login_post,
                timeout=45000
            ) as response_event:

                submit_button.click()

            response = response_event.value

            try:
                page.wait_for_load_state(
                    "domcontentloaded",
                    timeout=15000
                )
            except PlaywrightTimeoutError:
                pass

            print("\n========== LOGIN RESPONSE ==========")

            print("HTTP Status:", response.status)

            print(
                "Response URL:",
                response.url
            )

            print(
                "Redirect Location:",
                response.headers.get("location", "None")
            )

            print(
                "Final Browser URL:",
                page.url
            )

            if urlparse(page.url).path.lower() == "/login.aspx":
                print(
                    "\nThe browser remains on the login page. "
                    "Check for an invalid credential or CAPTCHA message."
                )
            else:
                print(
                    "\nThe browser navigated away from the login page. "
                    "Verify that the destination is the authenticated portal."
                )

            print("====================================")

            input(
                "\nPress Enter to close the browser..."
            )

        except PlaywrightTimeoutError:
            print(
                "\nTimed out waiting for the login response."
            )
            print("Current URL:", page.url)
            input("Press Enter to close...")

        except Exception as error:
            print("\nAutomation error:", error)
            input("Press Enter to close...")

        finally:
            browser.close()


if __name__ == "__main__":
    main()
