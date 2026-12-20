document.addEventListener("DOMContentLoaded", () => {
  const body = document.body;
  const themeButton = document.querySelector(".theme-toggle");
  const menuButton = document.querySelector(".menu-toggle");
  const navigation = document.querySelector(".navigation");
  const preference = window.matchMedia("(prefers-color-scheme: dark)");
  let selectedTheme = null;

  try {
    selectedTheme = localStorage.getItem("ddmo-docs-theme");
  } catch (error) {
    console.warn("Could not read the saved theme preference:", error);
  }

  function applyTheme(theme) {
    body.dataset.theme = theme;
    themeButton.textContent = theme === "dark" ? "Light mode" : "Dark mode";
    themeButton.setAttribute("aria-label", `Switch to ${theme === "dark" ? "light" : "dark"} mode`);
  }

  applyTheme(selectedTheme === "light" || selectedTheme === "dark"
    ? selectedTheme
    : preference.matches ? "dark" : "light");
  body.classList.add("js-ready");

  themeButton.addEventListener("click", () => {
    selectedTheme = body.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(selectedTheme);
    try {
      localStorage.setItem("ddmo-docs-theme", selectedTheme);
    } catch (error) {
      console.warn("Could not save the theme preference:", error);
    }
  });

  preference.addEventListener("change", (event) => {
    if (!selectedTheme) applyTheme(event.matches ? "dark" : "light");
  });

  menuButton.addEventListener("click", () => {
    const expanded = menuButton.getAttribute("aria-expanded") === "true";
    menuButton.setAttribute("aria-expanded", String(!expanded));
    navigation.classList.toggle("is-open", !expanded);
  });
});
