/*
 * Progressive enhancement for the gemma-decision HTML paper:
 * - Two-state system-aware color-scheme override (<meta name="color-scheme">)
 * - Native <dialog> lightbox for full-resolution figure inspection
 * - Accessible BibTeX clipboard copy + Print action
 */

(() => {
  'use strict';

  const STORAGE_KEY = 'color-scheme';
  const metaScheme = document.querySelector('meta[name="color-scheme"]');

  function getSystemScheme() {
    return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }

  function getStoredScheme() {
    try {
      const value = localStorage.getItem(STORAGE_KEY);
      return value === 'light' || value === 'dark' ? value : null;
    } catch {
      return null;
    }
  }

  function applyScheme(value) {
    if (!metaScheme) return;
    metaScheme.content = value === 'light' || value === 'dark' ? value : 'light dark';
  }

  // Two-state toggle: target = opposite of currently rendered scheme.
  // If target matches system preference, remove stored value to revert to system default.
  const themeBtn = document.getElementById('theme-toggle');
  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      const stored = getStoredScheme();
      const system = getSystemScheme();
      const current = stored ?? system;
      const target = current === 'dark' ? 'light' : 'dark';

      try {
        if (target === system) {
          localStorage.removeItem(STORAGE_KEY);
          applyScheme(null);
        } else {
          localStorage.setItem(STORAGE_KEY, target);
          applyScheme(target);
        }
      } catch {
        applyScheme(target === system ? null : target);
      }
    });
  }

  // Keep multiple tabs synchronized
  window.addEventListener('storage', (event) => {
    if (event.key === STORAGE_KEY) {
      applyScheme(getStoredScheme());
    }
  });

  // Print / Save PDF button
  const printBtn = document.getElementById('print-paper-btn');
  if (printBtn) {
    printBtn.addEventListener('click', () => window.print());
  }

  // Native <dialog> lightbox for figures
  const lightbox = document.getElementById('figure-lightbox');
  const lightboxImg = document.getElementById('lightbox-img');
  const lightboxTitle = document.getElementById('lightbox-title');
  const lightboxFullLink = document.getElementById('lightbox-full-link');

  if (lightbox && lightboxImg && lightboxTitle) {
    document.querySelectorAll('.figure-frame').forEach((btn) => {
      btn.addEventListener('click', () => {
        const img = btn.querySelector('img');
        const fullSrc = btn.dataset.fullSrc || (img ? img.currentSrc || img.src : '');
        const title = btn.dataset.captionTitle || (img ? img.alt : 'Figure');

        lightboxImg.src = fullSrc;
        lightboxImg.alt = img ? img.alt : title;
        lightboxTitle.textContent = title;
        if (lightboxFullLink) {
          lightboxFullLink.href = fullSrc;
        }
        lightbox.showModal();
      });
    });

    // Fallback backdrop click dismissal for browsers without native closedby="any"
    lightbox.addEventListener('click', (event) => {
      if (event.target === lightbox) {
        lightbox.close();
      }
    });
  }

  // Copy BibTeX button with polite live-region announcement
  const copyBtn = document.getElementById('copy-bibtex-btn');
  const bibtexCode = document.getElementById('bibtex-code');
  const copyStatus = document.getElementById('copy-bibtex-status');

  if (copyBtn && bibtexCode && copyStatus) {
    let timerId = null;
    copyBtn.addEventListener('click', async () => {
      const text = bibtexCode.textContent.trim();
      try {
        await navigator.clipboard.writeText(text);
        copyStatus.textContent = 'Copied BibTeX to clipboard.';
      } catch {
        const range = document.createRange();
        range.selectNodeContents(bibtexCode);
        const sel = window.getSelection();
        if (sel) {
          sel.removeAllRanges();
          sel.addRange(range);
        }
        copyStatus.textContent = 'Selected BibTeX (press Ctrl/Cmd+C to copy).';
      }
      if (timerId) clearTimeout(timerId);
      timerId = setTimeout(() => {
        copyStatus.textContent = '';
      }, 3500);
    });
  }
})();
