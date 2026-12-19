(ns audit.dataset-eval-charts
  "Pure inline SVG charts for the 6-Dataset Model Evaluator:
   Multi-model ROC, PR, Calibration, 1k/3k Milestone Trajectory,
   and Interactive 2D Embedding Manifold Scatter."
  (:require [audit.dataset-eval-state :as st]))

(def model-palette
  ["#22d3ee" "#a78bfa" "#10b981" "#f59e0b" "#f472b6" "#38bdf8"])

(defn model-color
  "Deterministic accent color for model index."
  [idx]
  (nth model-palette (mod (int idx) (count model-palette))))

(defn- fmt
  [v digits]
  (if (and (number? v) (not (js/isNaN v)))
    (.toFixed (double v) digits)
    "—"))

(def ^:private box {:w 360.0 :h 210.0 :l 38.0 :r 14.0 :t 12.0 :b 26.0})

(defn- map-x
  [v lo hi]
  (let [span (max 1e-6 (- hi lo))
        pw (- (:w box) (:l box) (:r box))]
    (+ (:l box) (* (/ (- (double v) lo) span) pw))))

(defn- map-y
  [v lo hi]
  (let [span (max 1e-6 (- hi lo))
        ph (- (:h box) (:t box) (:b box))]
    (- (:h box) (:b box) (* (/ (- (double v) lo) span) ph))))

(defn- polyline-str
  [pts]
  (apply str (interpose " " (map (fn [[x y]] (str (.toFixed x 1) "," (.toFixed y 1))) pts))))

(defn- unit-grid-tick
  [tk]
  (let [{:keys [w h l r t b]} box
        gx (map-x tk 0.0 1.0)
        gy (map-y tk 0.0 1.0)]
    ^{:key tk}
    [:g
     [:line {:x1 gx :y1 t :x2 gx :y2 (- h b) :stroke "#1e293b" :stroke-width "1"}]
     [:line {:x1 l :y1 gy :x2 (- w r) :y2 gy :stroke "#1e293b" :stroke-width "1"}]
     [:text {:x gx :y (- h 10) :text-anchor "middle" :fill "#64748b" :font-size "9"}
      (fmt tk 2)]
     [:text {:x (- l 5) :y (+ gy 3) :text-anchor "end" :fill "#64748b" :font-size "9"}
      (fmt tk 2)]]))

(defn- unit-grid-svg
  [x-label y-label diag?]
  (let [{:keys [w h l r t b]} box
        cx (/ (+ l (- w r)) 2.0)
        cy (/ (+ t (- h b)) 2.0)]
    [:g
     (for [tk [0.0 0.25 0.5 0.75 1.0]]
       [unit-grid-tick tk])
     (when diag?
       [:line {:x1 (map-x 0 0 1) :y1 (map-y 0 0 1)
               :x2 (map-x 1 0 1) :y2 (map-y 1 0 1)
               :stroke "#475569" :stroke-dasharray "4 4" :stroke-width "1"}])
     [:text {:x cx :y (- h 1) :text-anchor "middle" :fill "#94a3b8" :font-size "9.5"}
      x-label]
     [:text {:x 11 :y cy :text-anchor "middle" :fill "#94a3b8" :font-size "9.5"
             :transform (str "rotate(-90 11 " cy ")")}
      y-label]]))

(defn- curve-polyline
  [coords color active?]
  (when (seq coords)
    (let [pts (map (fn [[x y]] [(map-x x 0.0 1.0) (map-y y 0.0 1.0)]) coords)]
      [:polyline {:fill "none" :stroke color
                  :stroke-width (if active? "2.6" "1.4")
                  :stroke-opacity (if active? "1" "0.52")
                  :points (polyline-str pts)}])))

(defn- operating-dot
  [x y color title-txt]
  (let [cx (map-x x 0.0 1.0) cy (map-y y 0.0 1.0)]
    [:g
     [:circle {:cx cx :cy cy :r "7.5" :fill color :fill-opacity "0.22"}]
     [:circle {:cx cx :cy cy :r "4.2" :fill color :stroke "#070b14" :stroke-width "1.6"}
      [:title title-txt]]]))

(defn- model-legend
  [dataset active-model metric-key]
  (let [ids (st/ordered-model-ids dataset)]
    [:div.legend-row
     (for [[idx mid] (map-indexed vector ids)
           :let [m (st/lookup-by-id (:models dataset) mid)
                 v (get-in m [:metrics metric-key])]]
       ^{:key mid}
       [:span.legend-item {:class (when (= mid active-model) "legend-active")}
        [:span.legend-dot {:style {:background (model-color idx)}}]
        [:span (str (or (:label m) mid) " " (fmt v 4))]])]))

(defn roc-curve-card
  "Multi-model ROC curve with highlighted active model and live tau dot."
  [{:keys [dataset active-model sweep-pt]}]
  (let [ids (st/ordered-model-ids dataset)
        op (st/operating-point-coords sweep-pt)
        a-idx (max 0 (.indexOf ids active-model))]
    [:article.panel-card {:aria-label "Multi-Model ROC Curve"}
     [:div.panel-header
      [:h3.panel-title "ROC Curve (All Models)"]
      [:span.badge.mono (str "tau=" (fmt (:tau sweep-pt) 2)
                             " · TPR=" (fmt (:tpr op) 3) " FPR=" (fmt (:fpr op) 3))]]
     [:svg.eval-chart-svg {:viewBox "0 0 360 210" :role "img" :aria-label "ROC Curve"}
      [unit-grid-svg "False Positive Rate (FPR)" "True Positive Rate (TPR)" true]
      (for [[idx mid] (map-indexed vector ids)
            :let [m (st/lookup-by-id (:models dataset) mid)]]
        ^{:key mid}
        [curve-polyline (:roc_curve m) (model-color idx) (= mid active-model)])
      [operating-dot (:fpr op) (:tpr op) (model-color a-idx)
       (str "Operating point tau=" (fmt (:tau sweep-pt) 2))]]
     [model-legend dataset active-model :roc_auc]]))

(defn pr-curve-card
  "Multi-model Precision-Recall curve with live tau operating point."
  [{:keys [dataset active-model sweep-pt]}]
  (let [ids (st/ordered-model-ids dataset)
        op (st/operating-point-coords sweep-pt)
        a-idx (max 0 (.indexOf ids active-model))]
    [:article.panel-card {:aria-label "Multi-Model PR Curve"}
     [:div.panel-header
      [:h3.panel-title "Precision-Recall Curve"]
      [:span.badge.mono (str "Rec=" (fmt (:recall op) 3) " · Prec=" (fmt (:precision op) 3))]]
     [:svg.eval-chart-svg {:viewBox "0 0 360 210" :role "img" :aria-label "PR Curve"}
      [unit-grid-svg "Recall" "Precision" false]
      (for [[idx mid] (map-indexed vector ids)
            :let [m (st/lookup-by-id (:models dataset) mid)]]
        ^{:key mid}
        [curve-polyline (:pr_curve m) (model-color idx) (= mid active-model)])
      [operating-dot (:recall op) (:precision op) (model-color a-idx)
       (str "Operating point tau=" (fmt (:tau sweep-pt) 2))]]
     [model-legend dataset active-model :pr_auc]]))

(defn- cal-bin-dots
  [bins color]
  (let [max-c (max 1 (apply max 1 (map #(or (:count %) 0) bins)))]
    [:g
     (for [[i b] (map-indexed vector bins)
           :when (and (number? (:mean_pred b)) (number? (:frac_pos b)))]
       (let [cx (map-x (:mean_pred b) 0.0 1.0)
             cy (map-y (:frac_pos b) 0.0 1.0)
             rad (+ 2.6 (* 3.4 (/ (double (:count b 0)) max-c)))]
         ^{:key i}
         [:circle {:cx cx :cy cy :r (.toFixed rad 1) :fill color
                   :stroke "#070b14" :stroke-width "1.2"}
          [:title (str "Bin [" (fmt (:bin_lo b) 2) "," (fmt (:bin_hi b) 2)
                       "] pred=" (fmt (:mean_pred b) 3)
                       " actual=" (fmt (:frac_pos b) 3) " n=" (:count b))]]))]))

(defn calibration-curve-card
  "Multi-model reliability / calibration curve with proportional bin dots."
  [{:keys [dataset active-model]}]
  (let [ids (st/ordered-model-ids dataset)
        a-idx (max 0 (.indexOf ids active-model))
        am (st/active-model-entry dataset active-model)]
    [:article.panel-card {:aria-label "Calibration Reliability Curve"}
     [:div.panel-header
      [:h3.panel-title "Reliability / Calibration Curve"]
      [:span.badge.mono (str "Log-Loss=" (fmt (get-in am [:metrics :log_loss]) 4))]]
     [:svg.eval-chart-svg {:viewBox "0 0 360 210" :role "img" :aria-label "Calibration"}
      [unit-grid-svg "Mean Predicted Probability" "Observed Positive Fraction" true]
      (for [[idx mid] (map-indexed vector ids)
            :let [bins (:calibration (st/lookup-by-id (:models dataset) mid))
                  coords (keep #(when (and (number? (:mean_pred %)) (number? (:frac_pos %)))
                                  [(:mean_pred %) (:frac_pos %)]) bins)]]
        ^{:key mid}
        [curve-polyline coords (model-color idx) (= mid active-model)])
      [cal-bin-dots (:calibration am) (model-color a-idx)]]
     [model-legend dataset active-model :log_loss]]))

(defn- mini-track-pts
  [milestones k lo hi]
  (let [n (count milestones)
        pw (- 344.0 40.0)]
    (keep-indexed
     (fn [i ms]
       (when-let [v (get ms k)]
         (let [x (if (> n 1) (+ 40.0 (* (/ (double i) (dec n)) pw)) 192.0)
               y (- 82.0 (* (/ (- (double v) lo) (max 1e-6 (- hi lo))) 66.0))]
           [x y v (:iter ms)])))
     milestones)))

(defn- mini-track-lines
  [label lo hi r-pts x-pts]
  [:svg.milestone-svg {:viewBox "0 0 360 94" :role "img" :aria-label label}
   [:line {:x1 40 :y1 16 :x2 344 :y2 16 :stroke "#1e293b" :stroke-width "1"}]
   [:line {:x1 40 :y1 82 :x2 344 :y2 82 :stroke "#1e293b" :stroke-width "1"}]
   [:text {:x 36 :y 19 :text-anchor "end" :fill "#64748b" :font-size "8.5"} (fmt hi 3)]
   [:text {:x 36 :y 84 :text-anchor "end" :fill "#64748b" :font-size "8.5"} (fmt lo 3)]
   (when (seq x-pts)
     [:polyline {:fill "none" :stroke "#a78bfa" :stroke-width "1.8"
                 :stroke-dasharray "4 2" :points (polyline-str (map #(take 2 %) x-pts))}])
   (when (seq r-pts)
     [:polyline {:fill "none" :stroke "#22d3ee" :stroke-width "2.3"
                 :points (polyline-str (map #(take 2 %) r-pts))}])
   (for [[i [x y v it]] (map-indexed vector r-pts)]
     ^{:key i}
     [:circle {:cx x :cy y :r "3.2" :fill "#22d3ee" :stroke "#070b14" :stroke-width "1"}
      [:title (str "v" it ": " (fmt v 5))]])])

(defn- mini-track-svg
  [label milestones res-k xgb-k]
  (let [vals (keep identity (concat (map res-k milestones) (map xgb-k milestones)))
        lo (if (seq vals) (- (apply min vals) 0.005) 0.0)
        hi (if (seq vals) (+ (apply max vals) 0.005) 1.0)
        r-pts (mini-track-pts milestones res-k lo hi)
        x-pts (mini-track-pts milestones xgb-k lo hi)]
    [:div.milestone-track
     [:div.panel-header
      [:span.metric-label label]
      [:span.mono {:style {:font-size "0.72rem" :color "var(--text-muted)"}}
       (str "Res " (fmt (get (last milestones) res-k) 4)
            " · XGB " (fmt (get (last milestones) xgb-k) 4))]]
     [mini-track-lines label lo hi r-pts x-pts]]))

(defn milestone-trajectory-card
  "1k/3k Milestone Trajectory showing Residual APO vs XGB-Exact ROC-AUC & Log-Loss."
  [{:keys [dataset]}]
  (let [ms (:milestones dataset)
        first-it (:iter (first ms) 0)
        last-it (:iter (last ms) 0)]
    [:article.panel-card {:aria-label "Milestone Trajectory"}
     [:div.panel-header
      [:h3.panel-title (str "Milestone Trajectory (v" first-it " -> v" last-it ")")]
      [:div.legend-row
       [:span.legend-item [:span.legend-dot {:style {:background "#22d3ee"}}] "Res APO"]
       [:span.legend-item [:span.legend-dot {:style {:background "#a78bfa"}}] "XGB"]]]
     (if (seq ms)
       [:div.milestone-stack
        [mini-track-svg "Test ROC-AUC" ms :res_roc_auc :xgb_roc_auc]
        [mini-track-svg "Test Log-Loss" ms :res_log_loss :xgb_log_loss]]
       [:p.mono {:style {:color "var(--text-muted)"}} "No milestones recorded."])]))

(defn- dot-color
  [sample color-mode active-model model-order tau]
  (if (= color-mode :disagreement)
    (let [d (st/sample-disagreement sample model-order)]
      (cond (>= d 0.40) "#e879f9"
            (>= d 0.20) "#f59e0b"
            (>= d 0.08) "#22d3ee"
            :else "#475569"))
    (case (st/sample-status sample active-model tau)
      :tp "#10b981" :tn "#64748b" :fp "#f59e0b" :fn "#f43f5e" "#64748b")))

(defn- scatter-coord
  [v lo hi px0 span]
  (+ px0 (* (/ (- (double (or v 0.0)) lo) (max 1e-6 (- hi lo))) span)))

(defn- scatter-dot
  [s bounds color-mode active-model model-order tau sel? on-select]
  (let [cx (scatter-coord (:x2d s) (:x-min bounds) (:x-max bounds) 18.0 384.0)
        cy (- 262.0 (scatter-coord (:y2d s) (:y-min bounds) (:y-max bounds) 0.0 244.0))
        col (dot-color s color-mode active-model model-order tau)
        p (st/sample-prob s active-model)]
    ^{:key (:id s)}
    [:g {:class "scatter-dot-hit" :on-click #(on-select (:id s))}
     (when sel?
       [:circle {:cx cx :cy cy :r "8.5" :fill "none" :stroke "#f8fafc" :stroke-width "2"}])
     [:circle {:cx cx :cy cy :r (if sel? "5.2" "3.6") :fill col
               :fill-opacity (if sel? "1.0" "0.85")
               :stroke "#070b14" :stroke-width "0.9"}
      [:title (str "#" (:test_idx s) " y=" (:y_true s) " p=" (fmt p 3)
                   " (" (name (st/sample-status s active-model tau)) ")")]]]))

(defn- scatter-legend
  [color-mode]
  (if (= color-mode :disagreement)
    [:div.legend-row
     [:span.legend-item [:span.legend-dot {:style {:background "#475569"}}] "<0.08"]
     [:span.legend-item [:span.legend-dot {:style {:background "#22d3ee"}}] "0.08-0.20"]
     [:span.legend-item [:span.legend-dot {:style {:background "#f59e0b"}}] "0.20-0.40"]
     [:span.legend-item [:span.legend-dot {:style {:background "#e879f9"}}] ">=0.40"]]
    [:div.legend-row
     [:span.legend-item [:span.legend-dot {:style {:background "#10b981"}}] "TP"]
     [:span.legend-item [:span.legend-dot {:style {:background "#f59e0b"}}] "FP"]
     [:span.legend-item [:span.legend-dot {:style {:background "#f43f5e"}}] "FN"]
     [:span.legend-item [:span.legend-dot {:style {:background "#64748b"}}] "TN"]]))

(defn- scatter-header
  [n-samples color-mode on-set-color-mode]
  [:div.panel-header
   [:h3.panel-title (str "2D Embedding Manifold (" n-samples " Audited)")]
   [:div.header-meta {:role "group" :aria-label "2D scatter color mode"}
    [:button.btn {:type "button"
                  :class (when (= color-mode :status) "btn-active")
                  :aria-pressed (= color-mode :status)
                  :on-click #(on-set-color-mode :status)} "Status"]
    [:button.btn {:type "button"
                  :class (when (= color-mode :disagreement) "btn-active")
                  :aria-pressed (= color-mode :disagreement)
                  :on-click #(on-set-color-mode :disagreement)} "Disagreement"]]])

(defn scatter-2d-card
  "Interactive 2D SVG scatter of audited test samples colored by Status or Disagreement."
  [{:keys [samples active-model model-order tau color-mode selected-id
           on-select-sample on-set-color-mode]}]
  (let [bounds (st/scatter-bounds samples)
        others (remove #(= (:id %) selected-id) samples)
        sel (st/select-sample-by-id samples selected-id)]
    [:article.panel-card {:aria-label "2D Embedding Manifold Scatter"}
     [scatter-header (count samples) color-mode on-set-color-mode]
     [:svg.scatter-svg {:viewBox "0 0 420 280" :role "img" :aria-label "2D Scatter"}
      [:rect {:x 10 :y 10 :width 400 :height 260 :rx 6 :fill "#050814" :stroke "#1e293b"}]
      (for [s others]
        [scatter-dot s bounds color-mode active-model model-order tau false on-select-sample])
      (when sel
        [scatter-dot sel bounds color-mode active-model model-order tau true on-select-sample])]
     [scatter-legend color-mode]]))
