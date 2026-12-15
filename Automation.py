
import re
import time
from urllib.parse import urlparse,urljoin
import ollama
from playwright.sync_api import sync_playwright
from playwright.sync_api import Page

from playwright.sync_api import (
    sync_playwright,
    TimeoutError as PlaywrightTimeoutError
)

# The portal URL is the only fixed configuration.
LOGIN_URL = "https://login.gitam.edu/Login.aspx"
BADMINTON_COURTS_URL = "https://gsports.gitam.edu/schedule-facility/MTQ."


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

def dismiss_initial_popup(page):
    """
    Close the initial announcement modal if it is present.
    Uses common accessible/modal close controls rather than screen coordinates.
    """
    close_selectors = [
        'button[aria-label*="close" i]',
        'button[title*="close" i]',
        '[data-dismiss="modal"]',
        '[data-bs-dismiss="modal"]',
        'button.close',
        'button.btn-close',
        '[role="dialog"] button',
        '.modal button',
    ]

    for selector in close_selectors:
        locator = page.locator(selector).filter(visible=True)
        for i in range(min(locator.count(), 5)):
            candidate = locator.nth(i)
            try:
                if candidate.is_visible() and candidate.is_enabled():
                    # Prefer explicit close controls; dialog buttons are checked
                    # below by their text to avoid clicking an unrelated action.
                    label = " ".join([
                        candidate.inner_text(timeout=1000),
                        candidate.get_attribute("aria-label") or "",
                        candidate.get_attribute("title") or "",
                        candidate.get_attribute("class") or "",
                    ]).strip().lower()
                    if selector in (
                        '[role="dialog"] button', '.modal button'
                    ) and not re.search(r"close|×|✕|^x$", label):
                        continue
                    candidate.click(timeout=2500)
                    page.wait_for_timeout(500)
                    print("Announcement popup closed.")
                    return True
            except Exception:
                continue

    # Some versions use a close icon implemented as a non-button element.
    icon_close = page.locator(
        '[aria-label*="close" i], [title*="close" i]'
    ).filter(visible=True)
    if icon_close.count():
        try:
            icon_close.first.click(timeout=2500)
            page.wait_for_timeout(500)
            print("Announcement popup closed.")
            return True
        except Exception:
            pass

    print("No closable announcement popup was detected (or it was already closed).")
    return False

def open_quick_menu_and_gsports(page):
    """Click #menu, then choose the G-Sports entry inside #quickmenu."""
    menu_button = page.locator("#menu")
    menu_button.wait_for(state="visible", timeout=20000)
    menu_button.click()
    print("Clicked menu button (#menu).")

    quick_menu = page.locator("#quickmenu")
    quick_menu.wait_for(state="visible", timeout=15000)

    # The screenshot shows G-Sports as an anchor inside #quickmenu.
    sports_link = quick_menu.locator("a").filter(
        has_text=re.compile(r"^\s*G-Sports\s*$", re.I)
    )

    if sports_link.count() != 1:
        # Text may include extra whitespace or nested markup.
        sports_link = quick_menu.get_by_text(
            re.compile(r"^\s*G-Sports\s*$", re.I)
        )

    if sports_link.count() != 1:
        available = quick_menu.locator("a").all_inner_texts()
        raise RuntimeError(
            "Could not uniquely find G-Sports in #quickmenu. "
            f"Menu entries found: {available}"
        )

    sports_link.click()
    print("Clicked G-Sports.")

    # GITAM's menu item may load a view through JavaScript rather than navigate.
    try:
        page.wait_for_load_state("domcontentloaded", timeout=10000)
    except PlaywrightTimeoutError:
        pass
    page.wait_for_timeout(1500)
    print("Current page after selecting G-Sports:", page.url)

def find_frame_locator(page, selector):
    """Return (frame, locator) for the first matching visible element in any frame."""
    for frame in page.frames:
        try:
            locator = frame.locator(selector)
            for index in range(locator.count()):
                candidate = locator.nth(index)
                if candidate.is_visible():
                    return frame, candidate
        except Exception:
            continue
    return None, None
    
def open_badminton_courts(page, context):
    """Open the badminton-courts schedule link from the G-Sports page."""
    selector = f'a[href="{BADMINTON_COURTS_URL}"]'
    link_frame = None
    link = None

    # The G-Sports content can be rendered in an iframe, so search every frame.
    for _ in range(40):
        link_frame, link = find_frame_locator(page, selector)
        if link is not None:
            break
        page.wait_for_timeout(500)

    if link is None:
        raise RuntimeError(
            "Could not find the badminton-courts link with href="
            f"{BADMINTON_COURTS_URL!r}. Check whether the G-Sports page finished loading."
        )

    pages_before = list(context.pages)
    print("Found badminton-courts link:", link.get_attribute("href"))
    link.click()
    print("Clicked badminton courts.")

    # Give same-tab navigation, iframe navigation, or a new tab time to start.
    page.wait_for_timeout(1500)
    new_pages = [p for p in context.pages if p not in pages_before]
    if new_pages:
        schedule_page = new_pages[-1]
        try:
            schedule_page.wait_for_load_state("domcontentloaded", timeout=15000)
        except PlaywrightTimeoutError:
            pass
    else:
        schedule_page = page

    # Wait for the known facilities control in whichever frame hosts the schedule.
    schedule_frame = None
    for _ in range(60):
        for frame in schedule_page.frames:
            try:
                facilities = frame.locator("#facilities")
                if facilities.count() and facilities.first.is_visible():
                    schedule_frame = frame
                    break
            except Exception:
                continue
        if schedule_frame is not None:
            break
        schedule_page.wait_for_timeout(500)

    if schedule_frame is None:
        raise RuntimeError(
            "The badminton schedule page opened, but the #facilities dropdown "
            "was not found in the page or its frames. Current URL: "
            f"{schedule_page.url}"
        )

    print("Schedule page detected:", schedule_page.url)
    return schedule_page, schedule_frame

def get_select_options(select_locator):
    """Return the current options and whether each is disabled."""
    return select_locator.locator("option").evaluate_all("""
        options => options.map((option, index) => ({
            index,
            value: option.value,
            text: (option.textContent || "").trim(),
            disabled: option.disabled ||
                     !!(option.parentElement && option.parentElement.disabled)
        }))
    """)

def usable_options(select_locator):
    """Filter out placeholders, disabled options and explicitly unavailable choices."""
    ignored = re.compile(
        r"^(?:\s*|[-–—]+|select(?:\s+.+)?|choose(?:\s+.+)?|"
        r"please\s+select(?:\s+.+)?|--.*)$|"
        r"no\s+(?:dates?|options?|facilit(?:y|ies)|courts?)|"
        r"not\s+available|unavailable|fully\s+booked|closed",
        re.I,
    )
    return [
        option for option in get_select_options(select_locator)
        if not option["disabled"]
        and option["value"] != ""
        and not ignored.search(option["text"])
    ]

def choose_option(select_locator, option):
    """Select an option robustly by value, falling back to its visible label."""
    try:
        select_locator.select_option(value=option["value"], timeout=10000)
    except Exception:
        select_locator.select_option(label=option["text"], timeout=10000)
    return option["text"]

def wait_for_usable_options(select_locator, minimum=1, timeout_ms=20000):
    """Wait for a dropdown to be populated with enough selectable choices."""
    elapsed = 0
    while elapsed < timeout_ms:
        options = usable_options(select_locator)
        if len(options) >= minimum:
            return options
        time.sleep(0.5)
        elapsed += 500
    raise RuntimeError(
        f"Dropdown did not provide {minimum} selectable option(s). "
        f"Current options: {get_select_options(select_locator)}"
    )
def visible_select_metadata(frame):
    """Describe visible native select controls for label-based identification."""
    return frame.locator("select:visible").evaluate_all("""
        elements => elements.map((el, index) => {
            const labels = Array.from(el.labels || [])
                .map(label => (label.innerText || "").trim()).join(" ");
            const parentText = el.parentElement
                ? (el.parentElement.innerText || "").trim().slice(0, 180) : "";
            return {
                index,
                id: el.id || "",
                name: el.name || "",
                aria: el.getAttribute("aria-label") || "",
                title: el.title || "",
                labels,
                parentText
            };
        })
    """)

def select_badminton_date_facility_court(schedule_page, frame):
    """Choose the first available date, first facility, and Court 2."""
    visible_selects = frame.locator("select:visible")
    metadata = visible_select_metadata(frame)
    if visible_selects.count() < 3:
        raise RuntimeError(
            "Expected date, facility and court dropdowns, but found "
            f"{visible_selects.count()} visible native select(s). Metadata: {metadata}"
        )

    # The facility dropdown is explicitly identified by the supplied ID.
    facility = frame.locator("#facilities")
    if facility.count() != 1 or not facility.is_visible():
        raise RuntimeError("Could not uniquely identify the visible #facilities dropdown.")

    # Identify date by accessible text/attributes. If the site omits labels, use
    # the first visible select other than #facilities and a court selector.
    date_matches = []
    court_matches = []
    for item in metadata:
        # Prefer each control's own identifying attributes and associated label.
        # The parent container text is retained only for diagnostics because it
        # can contain labels for all three dropdowns at once.
        description = " ".join(str(item.get(k, "")) for k in (
            "id", "name", "aria", "title", "labels"
        )).lower()
        if re.search(r"date|booking day|select day", description):
            date_matches.append(item)
        if re.search(r"court", description):
            court_matches.append(item)

    facility_index = None
    for item in metadata:
        if item["id"].lower() == "facilities":
            facility_index = item["index"]
            break

    if len(date_matches) == 1:
        date_index = date_matches[0]["index"]
    else:
        date_candidates = [
            item for item in metadata
            if item["index"] != facility_index
            and item not in court_matches
        ]
        if not date_candidates:
            raise RuntimeError(f"Could not identify the date dropdown. Selects: {metadata}")
        date_index = date_candidates[0]["index"]

    if len(court_matches) == 1:
        court_index = court_matches[0]["index"]
    else:
        court_candidates = [
            item for item in metadata
            if item["index"] not in (facility_index, date_index)
        ]
        if len(court_candidates) != 1:
            raise RuntimeError(
                "Could not uniquely identify the court dropdown. "
                f"Select metadata: {metadata}"
            )
        court_index = court_candidates[0]["index"]

    if len({date_index, facility_index, court_index}) != 3:
        raise RuntimeError(f"Date/facility/court dropdown identification overlapped: {metadata}")

    date_select = visible_selects.nth(date_index)
    facility_select = frame.locator("#facilities")
    court_select = visible_selects.nth(court_index)

    # 1. Select the first enabled date option. The control may populate after load.
    date_options = wait_for_usable_options(date_select, minimum=1)
    selected_date = choose_option(date_select, date_options[0])
    print("Selected available date:", selected_date)

    # Changing the date can trigger AJAX updates to facility and court options.
    schedule_page.wait_for_timeout(1000)

    # 2. Select the first real facility option (after any placeholder entry).
    facility_options = wait_for_usable_options(facility_select, minimum=1)
    selected_facility = choose_option(facility_select, facility_options[0])
    print("Selected first facility:", selected_facility)

    # Facility selection can populate the court list asynchronously.
    schedule_page.wait_for_timeout(1000)
    court_options = wait_for_usable_options(court_select, minimum=1)

    # Prefer an option explicitly named Court 2. If labels are generic, choose
    # the second selectable option, matching the requested dropdown position.
    court_two = next(
        (option for option in court_options
         if re.search(r"\bcourt\s*[-#]?\s*2\b", option["text"], re.I)),
        None,
    )
    if court_two is None:
        if len(court_options) < 2:
            raise RuntimeError(
                "Court 2 is not available: the court dropdown has fewer than "
                f"two selectable options. Options: {court_options}"
            )
        court_two = court_options[1]

    selected_court = choose_option(court_select, court_two)
    print("Selected court:", selected_court)

    return {
        "date": selected_date,
        "facility": selected_facility,
        "court": selected_court,
    }

def main():
    username = "2026352346"
    password = "Varanasi@99"
    if not username or not password:
        raise ValueError("Username and password cannot be empty.")

    with sync_playwright() as playwright:

        browser = playwright.chromium.launch(
            headless=False
        )
        context = browser.new_context()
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
            
            page.wait_for_load_state("domcontentloaded")
            page.wait_for_timeout(1000)

            # Step 1: close the phishing-awareness/announcement popup.
            dismiss_initial_popup(page)

            # Step 2: click the top-right app launcher/menu (#menu).
            # Step 3: click G-Sports from the opened #quickmenu.
            open_quick_menu_and_gsports(page)
            # Step 4: open the badminton-courts schedule page.
            schedule_page, schedule_frame = open_badminton_courts(page, context)

            # Step 5: choose an available date, first facility, and Court 2.
            selections = select_badminton_date_facility_court(
                schedule_page, schedule_frame
            )
            print("\n========== BADMINTON SELECTIONS ==========")
            print("Date:", selections["date"])
            print("Facility:", selections["facility"])
            print("Court:", selections["court"])
            print("==========================================")

            input("\nSelections completed. Press Enter to close the browser...")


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
