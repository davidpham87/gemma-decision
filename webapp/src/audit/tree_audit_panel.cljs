(ns audit.tree-audit-panel
  "Reagent M3 panel for inspecting Three.js decision-tree split questions,
   scoring criteria, routed test examples, and reviewer judgments."
  (:require [audit.nav-select :as nav]
            [audit.three-tree :as three-tree]
            [audit.tree-audit-state :as tas]
            [cljs.reader :as reader]
            [reagent.core :as r]))

(def ^:private storage-key "gd-tree-reviews")
(defonce ^:private copied-edn? (r/atom false))

(defn load-reviews!
  "Loads persisted reviewer verdicts map from localStorage safely."
  []
  (try
    (when (exists? js/localStorage)
      (if-let [raw (.getItem js/localStorage storage-key)]
        (let [parsed (reader/read-string raw)]
          (if (map? parsed) parsed {}))
        {}))
    (catch :default _ {})))

(defn save-reviews!
  "Persists reviewer verdicts map to localStorage safely."
  [reviews]
  (try
    (when (exists? js/localStorage)
      (.setItem js/localStorage storage-key (pr-str (or reviews {}))))
    (catch :default _ nil)))

(defn- fmt
  [v digits]
  (if (number? v) (.toFixed (double v) digits) "—"))

(defn- now-iso
  []
  (.toISOString (js/Date.)))

(defn- copy-edn!
  [text]
  (when (and (exists? js/navigator) (.-clipboard js/navigator))
    (-> (.writeText (.-clipboard js/navigator) text)
        (.then (fn [_]
                 (reset! copied-edn? true)
                 (js/setTimeout #(reset! copied-edn? false) 1800)))
        (.catch (fn [_] nil)))))

(defn- verdict-btn-cls
  [verdict active?]
  (when active?
    (case verdict
      :correct "btn-active review-btn-ok"
      :incorrect "btn-active review-btn-bad"
      "btn-active review-btn-amb")))

(defn- status-badge-cls
  [status]
  (case status
    :tp "badge-tp" :tn "badge-tn" :fp "badge-fp" :fn "badge-fn" ""))

(defn- node-select-ctrl
  [iter-data nid on-select-node]
  [nav/adaptive-choice
   {:id "tree-node-select" :label "Split"
    :aria-label "Select tree split or leaf node to audit"
    :always-select? true :options (tas/node-selector-options iter-data)
    :value nid
    :on-change #(when-let [n (tas/resolve-selected-node iter-data {:id %})]
                  (on-select-node n))}])

(defn- tree-stage-header
  [{:keys [node collapsed? fs? iter-data on-select-node
           on-toggle-collapse on-expand-all on-toggle-fs]}]
  (let [nid (:id node)
        has-kids? (and node (not (:is_leaf node)))
        c? (contains? collapsed? nid)]
    [:div.panel-header
     [:h2.panel-title "Three.js Radial Decision Tree"]
     [:div.header-meta
      [node-select-ctrl iter-data nid on-select-node]
      (when has-kids?
        [:button.btn {:type "button" :on-click #(on-toggle-collapse nid)}
         (if c? "Expand Subtree" "Collapse Subtree")])
      [:button.btn {:type "button" :on-click on-expand-all} "Expand All"]
      [:button.btn {:type "button" :class (when fs? "btn-active")
                    :on-click on-toggle-fs}
       (if fs? "Exit Fullscreen" "Fullscreen")]]]))

(defn- drawer-meta-badges
  [node schema]
  (let [leaf? (:is_leaf node)
        pd? (= (:kind schema) "positive_description")]
    [:div.header-meta
     [:span.badge.mono (str (if leaf? "Leaf #" "Node #") (:id node))]
     [:span.badge (str "Depth " (or (:depth node) 0))]
     [:span.badge {:class (cond leaf? "badge-tn" pd? "badge-flip"
                                :else "badge-fp")}
      (cond leaf? "leaf" pd? "positive_description"
            :else (or (:kind schema) (:kind node) "split"))]
     (when-let [t (:temperature schema)] [:span.badge (str "T=" (fmt t 2))])
     (when-let [w (:linear_weight schema)] [:span.badge (str "w=" (fmt w 3))])]))

(defn- drawer-toolbar
  [node schema rsum reviews on-clear-reviews]
  (let [edn-str (tas/format-reviews-edn reviews)]
    [:div.panel-header
     [drawer-meta-badges node schema]
     [:div.header-meta
      [:span.badge.mono
       (str "Reviews: " (:total rsum) " (" (:correct rsum) " ok / "
            (:incorrect rsum) " bad / " (:ambiguous rsum) " amb)")]
      [:button.btn {:type "button" :disabled (zero? (:total rsum))
                    :on-click #(copy-edn! edn-str)}
       (if @copied-edn? "Copied EDN" "Copy Reviews EDN")]
      (when (pos? (count reviews))
        [:button.btn {:type "button" :on-click on-clear-reviews}
         "Clear Reviews"])]]))

(defn- choice-criteria-list
  [prefix css-cls choices]
  (when (seq choices)
    [:div.schema-choices
     (for [[idx txt] (map-indexed vector choices)]
       ^{:key idx}
       [:div.schema-choice {:class css-cls}
        [:span.choice-tag prefix] [:span txt]])]))

(defn- split-criteria-block
  [schema]
  (if (= (:kind schema) "positive_description")
    [:div.schema-details
     [choice-criteria-list "+" "choice-pos" (:pos_choices schema)]
     [choice-criteria-list "-" "choice-neg" (:neg_choices schema)]]
    [:div.schema-choices
     [:div.schema-choice.choice-pos
      [:span.choice-tag "+"]
      [:span (str "Positive class: " (or (:pos_label schema) "anger"))]]
     [:div.schema-choice.choice-neg
      [:span.choice-tag "-"]
      [:span (str "Contrastive boundary: "
                  (or (:neg_label schema) "other"))]]]))

(defn- split-question-card
  [node schema]
  (let [q (or (:policy_question schema)
              (str "Feature threshold split on "
                   (or (:dimension node) (:feature node))))]
    [:div.split-question-box
     [:div.metric-label
      (str "Question asked at this split · "
           (or (:dimension schema) (:dimension node) (:feature node)))]
     [:div.split-question-text q]
     [split-criteria-block schema]]))

(defn- ancestor-step-btn
  [step on-select-node]
  (let [{:keys [node schema branch]} step
        leaf? (:is_leaf node)
        br-lbl (case branch :left "-> LEFT" :right "-> RIGHT" :target "LEAF"
                     "")]
    ^{:key (:id node)}
    [:button.ancestor-step {:type "button"
                            :on-click #(on-select-node node)}
     [:div.header-meta
      [:span.badge.mono (str (if leaf? "Leaf #" "Node #") (:id node))]
      [:span.badge (or (:dimension node) (:feature node) "terminal")]
      (when (seq br-lbl) [:span.badge.badge-flip br-lbl])]
     [:div.ds-sub-text
      (if leaf?
        (str "Leaf p_anger=" (fmt (:p_anger node) 3)
             " · train n=" (or (:n_samples node) 0)
             " · pos=" (or (:n_pos node) 0))
        (str (or (:policy_question schema) (:feature node))
             " (tau <= " (fmt (:threshold node) 3) ")"))]]))

(defn- leaf-question-card
  [node ancestors on-select-node]
  [:div.split-question-box
   [:div.metric-label "Leaf Node — Root-to-Leaf Question Chain"]
   [:div.split-question-text
    (str "p(anger) = " (fmt (:p_anger node) 3) " · train n="
         (or (:n_samples node) 0) " (" (or (:n_pos node) 0) " anger)"
         " · log_loss=" (fmt (:log_loss node) 4))]
   (into [:div.ancestor-chain-list]
         (map #(ancestor-step-btn % on-select-node) ancestors))])

(defn- child-summary-line
  [label child-node test-cnt test-pos]
  [:div.split-route-card
   [:div.metric-label label]
   [:div.mono.ds-strong
    (if child-node
      (str (if (:is_leaf child-node) "Leaf #" "Node #") (:id child-node)
           " · p=" (fmt (:p_anger child-node) 3)
           " · train n=" (or (:n_samples child-node) 0))
      "—")]
   [:div.ds-sub-text
    (str "Audited test: " test-cnt " rows (" test-pos " anger)")]])

(defn- active-point-callout
  [active-entry thr]
  (when active-entry
    (let [{:keys [point split-score margin branch status]} active-entry]
      [:div.node-question-banner
       [:div.header-meta
        [:span.mono.ds-strong (str "Active Input #" (:test_idx point))]
        [:span.badge {:class (status-badge-cls status)} (name status)]
        [:span.badge.mono (str "score=" (fmt split-score 3)
                               " vs " (fmt thr 3)
                               " (margin " (when (and margin (pos? margin)) "+")
                               (fmt margin 3) ")")]
        [:span.badge.badge-flip (str "-> " (name branch))]]
       [:div.ds-sub-text (:text point)]])))

(defn- routing-strip
  [{:keys [node left-node right-node n-reaching left-count left-pos
           right-count right-pos error-count active-entry]}]
  (let [thr (:threshold node)]
    [:div.split-routing-wrap
     [:div.split-routing-grid
      [child-summary-line (str "LEFT (score <= " (fmt thr 3) ")")
       left-node left-count left-pos]
      [child-summary-line (str "RIGHT (score > " (fmt thr 3) ")")
       right-node right-count right-pos]
      [:div.split-route-card
       [:div.metric-label "Audited Coverage"]
       [:div.mono.ds-strong (str n-reaching " test rows")]
       [:div.ds-sub-text (str error-count " errors (FP/FN) at this split")]]]
     [active-point-callout active-entry thr]]))

(defn- review-buttons-row
  [opts current-verdict on-pick on-clear]
  [:div.header-meta {:role "group" :aria-label "Reviewer verdict"}
   (for [[v lbl] opts
         :let [act? (= current-verdict v)]]
     ^{:key v}
     [:button.btn {:type "button" :aria-pressed act?
                   :class (verdict-btn-cls v act?)
                   :on-click #(if act? (on-clear) (on-pick v))}
      lbl])])

(defn- make-example-entry
  [iter-idx node schema item verdict note]
  (let [pt (:point item)]
    {:kind :example :iter (int iter-idx) :node-id (:id node)
     :test-idx (:test-idx item) :feature (:feature node)
     :question (or (:policy_question schema) (:feature node))
     :score (:split-score item) :threshold (:threshold node)
     :branch (:branch item) :y-true (:y-true item)
     :verdict verdict :note (or note "") :updated-at (now-iso)}))

(defn- example-card-header
  [item emotions on-focus-point]
  (let [pt (:point item)
        br-txt (if (= (:branch item) :right) "YES (RIGHT)" "NO (LEFT)")
        margin (:margin item)]
    [:div.panel-header
     [:div.header-meta
      [:span.badge.mono (str "#" (:test-idx item))]
      [:span.badge {:class (status-badge-cls (:status item))}
       (name (:status item))]
      [:span.badge.mono
       (str "score=" (fmt (:split-score item) 3) " -> " br-txt
            " (" (when (and margin (pos? margin)) "+") (fmt margin 3) ")")]
      [:span.badge (str "y=" (:y-true item)
                        (when (seq emotions) (str " · " emotions)))]]
     [:button.btn {:type "button" :on-click #(on-focus-point (:id pt))}
      "Focus"]]))

(defn- example-audit-card
  [{:keys [iter-idx node schema item review on-set-review
           on-clear-review on-focus-point]}]
  (let [pt (:point item)
        rkey (tas/example-review-key iter-idx (:id node) (:test-idx item))
        v (:verdict review)
        em (apply str (interpose ", " (:emotions pt)))
        save #(on-set-review rkey (make-example-entry iter-idx node schema
                                                      item %1 %2))]
    ^{:key (:test-idx item)}
    [:article.split-example-card
     [example-card-header item em on-focus-point]
     [:p.example-text (:text pt)]
     [:div.review-controls-row
      [review-buttons-row tas/example-verdict-options v
       #(save % (:note review)) #(on-clear-review rkey)]
      [:input.filter-input.review-note-input
       {:type "text" :placeholder "Reviewer note (optional)..."
        :aria-label (str "Review note for example #" (:test-idx item))
        :value (or (:note review) "") :on-change #(save v (.. % -target -value))}]]]))

(defn- examples-more-row
  [limit total on-set-limit]
  (when (or (> total limit) (> limit 6))
    [:div.header-meta
     (when (> total limit)
       [:button.btn {:type "button" :on-click #(on-set-limit 20)}
        (str "Show more (" (min 20 total) ")")])
     (when (> limit 6)
       [:button.btn {:type "button" :on-click #(on-set-limit 6)} "Show 6"])]))

(defn- examples-slice-header
  [n-shown n-filtered slice-key on-set-slice]
  [:div.panel-header
   [:div.header-meta
    [:span.metric-label "Audited examples at this split"]
    [:span.badge.mono (str n-shown " / " n-filtered)]]
   [nav/adaptive-choice
    {:id "tree-audit-slice" :aria-label "Filter split examples"
     :options tas/slice-options :value slice-key :on-change on-set-slice}]])

(defn- render-example-item
  [props node schema item]
  (let [rk (tas/example-review-key (:iter-idx props) (:id node)
                                   (:test-idx item))]
    [example-audit-card
     (assoc props :node node :schema schema :item item
            :review (get (:reviews props) rk))]))

(defn- examples-workbench
  [{:keys [summary slice-key limit on-set-slice on-set-limit] :as props}]
  (let [node (:node summary)
        filtered (tas/filter-node-points (:points summary) slice-key)
        shown (take limit filtered)]
    [:div.split-examples-wrap
     [examples-slice-header (count shown) (count filtered) slice-key
      on-set-slice]
     (if (seq shown)
       (into [:div.split-example-list]
             (map #(render-example-item props node (:schema summary) %) shown))
       [:div.ds-sub-text "No audited examples match this slice at this node."])
     [examples-more-row limit (count filtered) on-set-limit]]))

(defn- make-node-entry
  [iter-idx node schema verdict note]
  {:kind :node :iter (int iter-idx) :node-id (:id node) :test-idx nil
   :feature (:feature node)
   :question (or (:policy_question schema) (:feature node))
   :score nil :threshold (:threshold node) :branch nil :y-true nil
   :verdict verdict :note (or note "") :updated-at (now-iso)})

(defn- split-verdict-row
  [iter-idx node schema reviews on-set-review on-clear-review]
  (let [rkey (tas/node-review-key iter-idx (:id node))
        review (get reviews rkey)
        v (:verdict review)]
    [:div.split-verdict-box
     [:div.metric-label "Overall Split / Node Judgment"]
     [:div.review-controls-row
      [review-buttons-row tas/node-verdict-options v
       #(on-set-review rkey (make-node-entry iter-idx node schema
                                             % (:note review)))
       #(on-clear-review rkey)]
      [:input.filter-input.review-note-input
       {:type "text" :placeholder "Rationale for split verdict..."
        :aria-label "Split-level reviewer rationale"
        :value (or (:note review) "")
        :on-change #(on-set-review
                     rkey (make-node-entry iter-idx node schema
                                           v (.. % -target -value)))}]]]))

(defn- edn-preview-details
  [reviews]
  (when (pos? (count reviews))
    [:details.raw-json-details
     [:summary (str "Preview / Copy Reviews EDN (" (count reviews) " items)")]
     [:pre.raw-json-pre (tas/format-reviews-edn reviews)]]))

(defn- audit-drawer-body
  [node summary rsum props]
  [:div.tree-audit-drawer
   [drawer-toolbar node (:schema summary) rsum (:reviews props)
    (:on-clear-all-reviews props)]
   (if (:is_leaf node)
     [leaf-question-card node (:ancestors summary) (:on-select-node props)]
     [:<>
      [split-question-card node (:schema summary)]
      [routing-strip summary]
      [examples-workbench (assoc props :summary summary)]])
   [split-verdict-row (:iter-idx props) node (:schema summary) (:reviews props)
    (:on-set-review props) (:on-clear-review props)]
   [edn-preview-details (:reviews props)]])

(defn tree-stage-card
  "Combined Three.js Radial Decision Tree stage + Split Question Auditor."
  [{:keys [data iter-idx iter-data active-path collapsed-ids selected-node
           active-point fs? reviews on-select-node on-toggle-collapse]
    :as props}]
  (let [node (tas/resolve-selected-node iter-data selected-node)
        summary (tas/split-audit-summary data iter-idx iter-data node
                                         active-point)
        rsum (tas/review-summary reviews iter-idx)]
    [:section#panel-tree.panel-card {:class (when fs? "panel-fullscreen")
                                     :aria-label "Three.js Radial Decision Tree"}
     [tree-stage-header (assoc props :node node :collapsed? collapsed-ids)]
     [three-tree/radial-tree-view
      {:tree-data (:tree iter-data) :active-path-ids active-path
       :collapsed-ids collapsed-ids :selected-node-id (:id node)
       :node-verdicts (:node-verdicts rsum)
       :on-toggle-collapse on-toggle-collapse
       :on-select-node on-select-node}]
     (when summary [audit-drawer-body node summary rsum props])]))
