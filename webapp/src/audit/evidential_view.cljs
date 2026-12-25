(ns audit.evidential-view
  "Pure Reagent UI components for Evidential (p, r, u) / (b, d, u) rendering:
   stacked Belief/Uncertainty/Disbelief bar, relevance badges, and
   irrel (insufficient / out-of-scope) criteria pills."
  (:require [audit.diag-core :as dc]
            [audit.diag-inputs :as di]))

(defn- pct-str
  [x]
  (str (.toFixed (* 100.0 (double x)) 1) "%"))

(defn- bar-segment
  [cls width-pct bg title-txt]
  [:div {:class cls
         :title title-txt
         :style {:width width-pct :height "10px" :background bg}}])

(defn- pru-badges
  [{:keys [p r u]}]
  [:div.header-meta
   [:span.badge.mono (str "p=" (dc/fmt-num p 3))]
   [:span.badge.mono (str "r=" (dc/fmt-num r 3))]
   [:span.badge.mono (str "u=" (dc/fmt-num u 3))]
   (when (>= u 0.5)
     [:span.badge.badge-fn "LOW RELEVANCE (u>=0.5)"])])

(defn- bdu-track
  [{:keys [b u d]}]
  [:div.diag-bdu-track
   {:style {:display "flex" :width "100%" :height "10px"
            :border-radius "5px" :overflow "hidden"
            :margin-top "4px" :background "#2b2f36"}}
   (bar-segment "bdu-belief" (pct-str b) "#81c995"
                (str "Belief b=" (dc/fmt-num b 3)))
   (bar-segment "bdu-uncertainty" (pct-str u) "#fbbc04"
                (str "Uncertainty u=" (dc/fmt-num u 3)))
   (bar-segment "bdu-disbelief" (pct-str d) "#f28b82"
                (str "Disbelief d=" (dc/fmt-num d 3)))])

(defn evidential-bar
  "Renders a stacked Belief (b_j, green) / Uncertainty (u_j, amber) /
   Disbelief (d_j, red) horizontal bar with compact p/r/u badges and a
   LOW RELEVANCE (u>=0.5) warning badge when uncertainty is >= 0.5."
  [spec]
  (when-let [t (di/evidential-triplet spec)]
    [:div.diag-evidential-bar.diag-mt
     {:role "group" :aria-label "Evidential belief, uncertainty, disbelief"}
     (pru-badges t)
     (bdu-track t)]))

(defn irrel-criteria-pills
  "Renders irrel (insufficient / out-of-scope) prompt pills when present."
  [nd]
  (when-let [irrels (seq (:irrel nd))]
    [:div.diag-irrel-pills
     (map-indexed
      (fn [i txt]
        ^{:key (str "irrel-" i)}
        [:div.badge.badge-fn.diag-choice-pill
         (str "? " txt " (insufficient / out-of-scope)")])
      irrels)]))

(defn relevance-badge
  "Compact Rel (r) / Unc (u) badge when relevance or uncertainty is present."
  [row]
  (when (or (number? (:relevance row)) (number? (:uncertainty row)))
    (let [t (di/evidential-triplet row)
          r (or (:r t) (:relevance row) (- 1.0 (double (:uncertainty row))))
          u (or (:u t) (- 1.0 (double r)))]
      [:span.badge.mono {:class (when (>= u 0.5) "badge-fn")}
       (str "Rel " (dc/fmt-num r 2) " · Unc " (dc/fmt-num u 2))])))
