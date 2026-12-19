(ns audit.theme
  "Material Design 3 Light/Dark theme state and persistence."
  (:require [reagent.core :as r]))

(defn read-initial-theme
  "Reads persisted theme from localStorage or HTML data-theme, default :dark."
  []
  (let [stored (when (exists? js/localStorage)
                 (try (.getItem js/localStorage "gd-theme")
                      (catch :default _ nil)))
        attr (when (exists? js/document)
               (some-> js/document .-documentElement
                       (.getAttribute "data-theme")))]
    (if (= (or stored attr) "light") :light :dark)))

(defonce theme-atom (r/atom (read-initial-theme)))

(defn next-theme
  "Flips :dark <-> :light."
  [t]
  (if (= t :light) :dark :light))

(defn apply-theme!
  "Sets data-theme on <html> and persists preference in localStorage."
  [t]
  (let [s (name t)]
    (when (exists? js/document)
      (.setAttribute (.-documentElement js/document) "data-theme" s))
    (when (exists? js/localStorage)
      (try (.setItem js/localStorage "gd-theme" s)
           (catch :default _ nil)))
    (reset! theme-atom t)))

(defn toggle-theme!
  "Toggles active M3 color scheme between dark and light."
  []
  (apply-theme! (next-theme @theme-atom)))

(defn theme-toggle-button
  "Compact M3 tonal pill button toggling Light / Dark color schemes."
  []
  (let [t @theme-atom
        dark? (= t :dark)]
    [:button.btn.theme-toggle-btn
     {:type "button"
      :aria-pressed (not dark?)
      :aria-label (if dark? "Switch to Material Light theme"
                      "Switch to Material Dark theme")
      :on-click toggle-theme!}
     (if dark? "Light" "Dark")]))
