(ns audit.datasets-panel
  "Tab 4: Datasets & Embeddings catalog browser, empirical runtime projections,
   linked artifacts inspector, and EDN comment snippet generator."
  (:require [audit.datasets-state :as ds]
            [audit.nav-select :as nav]
            [reagent.core :as r]))

(defonce ^:private copied-id (r/atom nil))

(defn- copy-to-clipboard!
  [key-id text]
  (when (and (exists? js/navigator) (.-clipboard js/navigator))
    (-> (.writeText (.-clipboard js/navigator) text)
        (.then (fn [_]
                 (reset! copied-id key-id)
                 (js/setTimeout #(when (= @copied-id key-id)
                                   (reset! copied-id nil))
                                1800)))
        (.catch (fn [_] nil)))))

(defn- kpi-card
  [label val sub cls]
  [:div.kpi-card {:class cls}
   [:div.metric-label label]
   [:div.metric-val val]
   (when sub [:div.kpi-sub sub])])

(defn- kpi-strip
  [kpis]
  [:div.kpi-grid
   [kpi-card "Trained & Embedded" (:trained-embedded kpis)
    (str (ds/format-int (:total-emb-rows kpis)) " rows") "kpi-trained"]
   [kpi-card "Ready Now (Img+Txt)" (:ready-image-text kpis)
    (str (:benchmarked-external kpis) " ext bench") "kpi-ready"]
   [kpi-card "Image-Only" (:ready-image-only kpis)
    "unimodal visual" "kpi-img"]
   [kpi-card "Needs Wrapper" (:needs-wrapper kpis)
    "audio / video" "kpi-wrap"]
   [kpi-card "Excluded / Traps" (:excluded-trap kpis)
    "rot / ToU / dup" "kpi-excluded"]
   [kpi-card "Committed Storage" (ds/format-bytes (:total-emb-bytes kpis))
    (str (:total kpis) " total entries") "kpi-storage"]])

(defn- baseline-rate-line
  [label m pairs]
  [:div.baseline-row
   [:span.badge label]
   (for [[k lbl] pairs]
     ^{:key (name k)}
     [:span.mono.baseline-chip
      (str lbl ": " (ds/format-rate (get m k)))])])

(defn- vt-scaling-strip
  [vt-list]
  (when (seq vt-list)
    [:div.baseline-row
     [:span.badge.badge-flip "VT Scaling (T4)"]
     (for [item vt-list]
       ^{:key (:vt item)}
       [:span.mono.baseline-chip
        (str "vt=" (:vt item) " "
             (ds/format-rate (:t4_img_ips item))
             " (" (.toFixed (double (or (:mult item) 1.0)) 2) "x)")])]))

(defn- baselines-header
  [proj-mode on-set-proj-mode]
  [:div.panel-header
   [:h2.panel-title "Empirical Baselines & Vision-Token Scaling"]
   [:div.header-meta {:role "group" :aria-label "Projection scope"}
    (for [[mode lbl] [[:full "Full Dataset"] [:sample_10k "Sample 10,000"]]]
      ^{:key (name mode)}
      [:button.btn {:type "button"
                    :class (when (= proj-mode mode) "btn-active")
                    :aria-pressed (= proj-mode mode)
                    :on-click #(on-set-proj-mode mode)} lbl])]])

(defn- baselines-rates
  [b]
  (let [a100 (:a100 b)]
    [:div.baseline-grid
     [baseline-rate-line "CPU" (:cpu b)
      [[:short_text_ips "Short"] [:medium_text_ips "Med"]
       [:long_text_ips "Long"] [:img_vt70_ips "Img vt70"]]]
     [baseline-rate-line "Colab T4" (:t4 b)
      [[:short_text_ips "Short"] [:medium_text_ips "Med"]
       [:long_text_ips "Long"] [:img_vt70_ips "Img"]
       [:img_diagram_vt70_ips "Diagram"]]]
     [:div.baseline-row
      [:span.badge.badge-tp "A100 Proj"]
      [:span.mono.baseline-chip
       (str (or (:speedup_low a100) 5) "x-"
            (or (:speedup_high a100) 8) "x vs T4")]]]))

(defn- baselines-bar
  [catalog proj-mode on-set-proj-mode]
  (let [b (:projection_baselines catalog)]
    [:section.panel-card {:aria-label "Empirical Baselines and Scaling"}
     [baselines-header proj-mode on-set-proj-mode]
     [baselines-rates b]
     [vt-scaling-strip (:vt_scaling b)]]))

(defn- domain-options
  [datasets]
  (into [["all" "All Domains"]]
        (map #(vector % (ds/human-label %))
             (ds/unique-field-values datasets :domain))))

(defn- modality-options
  [datasets]
  (into [["all" "All Modalities"]]
        (map #(vector % (ds/human-label %))
             (ds/unique-field-values datasets :modality))))

(defn- catalog-status-domain-controls
  [datasets filters on-update-filter]
  [:<>
   [nav/adaptive-choice
    {:id "catalog-status-filter" :label "Status"
     :aria-label "Filter datasets by status"
     :options (ds/status-options-with-counts datasets)
     :value (:status filters) :always-select? true
     :on-change #(on-update-filter :status %)}]
   [nav/adaptive-choice
    {:id "catalog-domain-filter" :label "Domain"
     :aria-label "Filter datasets by domain"
     :options (domain-options datasets)
     :value (:domain filters) :always-select? true
     :on-change #(on-update-filter :domain %)}]])

(defn- catalog-mod-sort-controls
  [datasets filters sort-key on-update-filter on-set-sort]
  (let [sorts (mapv (fn [[k l]] [(name k) l]) ds/sort-options)]
    [:<>
     [nav/adaptive-choice
      {:id "catalog-modality-filter" :label "Modality"
       :aria-label "Filter datasets by modality"
       :options (modality-options datasets)
       :value (:modality filters) :always-select? true
       :on-change #(on-update-filter :modality %)}]
     [nav/adaptive-choice
      {:id "catalog-sort-select" :label "Sort"
       :aria-label "Sort catalog datasets"
       :options sorts :value (name sort-key) :always-select? true
       :on-change #(on-set-sort (keyword %))}]]))

(defn- filter-selects-row
  [{:keys [datasets filters sort-key shown-count on-update-filter
           on-set-sort on-reset-filters]}]
  (let [active? (or (ds/filters-active? filters) (not= sort-key :status))]
    [:div.filter-controls-row
     [catalog-status-domain-controls datasets filters on-update-filter]
     [catalog-mod-sort-controls datasets filters sort-key
      on-update-filter on-set-sort]
     [:div.choice-field
      [:label.choice-label {:for "catalog-search-input"} "Search"]
      [:input#catalog-search-input.filter-input
       {:type "search" :value (:query filters)
        :aria-label "Search name, id, alias, .npz, caveat, or comment"
        :placeholder "name, id, alias, .npz..."
        :on-change #(on-update-filter :query (.. % -target -value))}]]
     [:span.badge (str shown-count " / " (count datasets) " shown")]
     (when active?
       [:button.btn {:type "button" :on-click on-reset-filters}
        "Reset filters"])]))

(defn- filter-bar
  [ctx]
  [:section.panel-card {:aria-label "Dataset Filters"}
   [filter-selects-row ctx]])

(defn- sources-cell
  [item]
  [:div.ds-links-col
   [:div.ds-source-links
    (for [src (:sources item)]
      ^{:key (or (:url src) (:label src))}
      (if (:url src)
        [:a.ds-link {:href (:url src) :target "_blank" :rel "noreferrer"}
         (or (:label src) (:kind src))]
        [:span.badge (or (:label src) (:kind src))]))]
   [:div.ds-meta-badges
    (when (:access item)
      [:span.badge (ds/human-label (:access item))])
    (when (:license item)
      [:span.ds-sub-text (:license item)])]])

(defn- embeddings-cell
  [item]
  (let [embs (:embeddings item)
        arts (:linked_artifacts item)
        tot-bytes (ds/dataset-emb-bytes item)]
    (if (seq embs)
      [:div.ds-links-col
       [:span.mono.ds-strong (str (count embs) " file(s) · "
                                  (ds/format-bytes tot-bytes))]
       (for [emb (take 2 embs)]
         ^{:key (:path emb)}
         [:span.mono.ds-path-preview (:path emb)])
       (when (seq arts)
         [:span.ds-sub-text (str (count arts) " linked artifact(s)")])]
      [:div.ds-links-col
       [:span.ds-sub-text "Not embedded"]
       (when (seq arts)
         [:span.ds-sub-text (str (count arts) " artifact(s)")])])))

(defn- projection-cell
  [item proj-mode]
  (let [p (ds/projection-for item proj-mode)
        meas? (= (:basis p) "measured")
        a100-lo (ds/format-duration (:a100_8x_sec p))
        a100-hi (ds/format-duration (:a100_5x_sec p))]
    (if-not p
      [:span.ds-sub-text "—"]
      [:div.ds-proj-col
       [:div.ds-proj-line
        [:span.ds-proj-lbl "CPU"]
        [:span.mono (ds/format-duration (:cpu_sec p))]]
       [:div.ds-proj-line
        [:span.ds-proj-lbl "T4"]
        [:span.mono (ds/format-duration (:t4_sec p))]
        [:span.badge {:class (if meas? "badge-tp" "badge-tn")}
         (if meas? "measured" "proj")]]
       [:div.ds-proj-line
        [:span.ds-proj-lbl "A100"]
        [:span.mono (str a100-lo "–" a100-hi)]]])))

(defn- embedding-detail-row
  [emb]
  ^{:key (:path emb)}
  [:div.ds-detail-item
   [:span.mono.ds-strong (:path emb)]
   [:div.header-meta
    (when (:kind emb) [:span.badge (:kind emb)])
    (when (:dim emb) [:span.badge.mono (str (:dim emb) "d")])
    (when (:quant emb) [:span.badge.mono (:quant emb)])
    (when (:bytes emb) [:span.badge.mono (ds/format-bytes (:bytes emb))])
    (when (:gpu emb) [:span.badge (:gpu emb)])
    (when (:measured_sec emb)
      [:span.badge.badge-tp.mono
       (str (ds/format-duration (:measured_sec emb))
            " @ " (ds/format-rate (:measured_ips emb)))])]
   (when (:notes emb) [:div.ds-sub-text (:notes emb)])])

(defn- comment-card
  [c]
  ^{:key (or (:id c) (:body c))}
  [:div.comment-item
   [:div.comment-head
    [:span.ds-strong (or (:author c) "reviewer")]
    [:span.mono.ds-sub-text (or (:created_at c) "")]
    (for [tag (:tags c)]
      ^{:key tag} [:span.badge (name tag)])]
   [:div.comment-body (:body c)]])

(defn- draft-inputs
  [ds-id draft on-update-draft]
  [:<>
   [:div.draft-grid
    [:input.filter-input
     {:type "text" :placeholder "Author" :value (or (:author draft) "")
      :on-change #(on-update-draft ds-id :author (.. % -target -value))}]
    [:input.filter-input
     {:type "text" :placeholder "Tags (comma-separated)"
      :value (or (:tags draft) "")
      :on-change #(on-update-draft ds-id :tags (.. % -target -value))}]]
   [:textarea.draft-textarea
    {:rows 2 :placeholder "Write curation note, caveat, or license check..."
     :value (or (:body draft) "")
     :on-change #(on-update-draft ds-id :body (.. % -target -value))}]])

(defn- comment-draft-form
  [ds-id draft on-update-draft]
  (let [cid (or (not-empty (:id draft)) (str ds-id "-note"))
        edn-text (ds/format-comment-edn (assoc draft :id cid))
        copied? (= @copied-id ds-id)]
    [:div.edn-copy-box
     [:div.panel-header
      [:span.ds-strong "Draft Comment → EDN Snippet"]
      [:span.ds-sub-text
       "Copy EDN snippet for data/catalog/datasets.edn (local draft only)"]]
     [draft-inputs ds-id draft on-update-draft]
     [:pre.raw-json-pre edn-text]
     [:div.header-meta
      [:button.btn {:on-click #(copy-to-clipboard! ds-id edn-text)}
       (if copied? "Copied EDN!" "Copy EDN Snippet")]]]))

(defn- detail-artifacts-block
  [item proj]
  [:div.ds-detail-col
   [:div.panel-title "Embeddings & Linked Artifacts"]
   (if (seq (:embeddings item))
     (into [:div.ds-detail-list] (map embedding-detail-row (:embeddings item)))
     [:div.ds-sub-text "No committed embeddings yet."])
   (when (seq (:linked_artifacts item))
     [:div.ds-artifact-list
      (for [a (:linked_artifacts item)]
        ^{:key (str (:kind a) "-" (:path a))}
        [:span.badge.mono (str (:kind a) ": " (:path a))])])
   (when (seq (:caveats item))
     [:div.ds-caveats
      [:div.metric-label "Caveats"]
      [:ul (for [[idx c] (map-indexed vector (:caveats item))]
             ^{:key idx} [:li c])]])
   (when (:notes proj)
     [:div.ds-sub-text (str "Projection note: " (:notes proj))])])

(defn- detail-comments-block
  [item draft on-update-draft on-jump-examples on-jump-evaluator]
  [:div.ds-detail-col
   [:div.panel-header
    [:div.panel-title (str "Comments (" (count (:comments item)) ")")]
    [:div.header-meta
     (when (and on-jump-evaluator (ds/evaluator-dataset? (:id item)))
       [:button.btn {:type "button"
                     :on-click #(on-jump-evaluator (:id item))}
        "Open in Evaluator"])
     [:button.btn.btn-active {:type "button"
                              :on-click #(on-jump-examples (:id item))}
      "Jump to Examples ->"]]]
   (if (seq (:comments item))
     (into [:div.comment-list] (map comment-card (:comments item)))
     [:div.ds-sub-text "No catalog comments recorded yet."])
   [comment-draft-form (:id item) draft on-update-draft]])

(defn- expanded-detail-row
  [item proj-mode draft on-update-draft on-jump-examples on-jump-evaluator]
  (let [proj (ds/projection-for item proj-mode)]
    [:tr.ds-detail-tr
     [:td {:col-span 6}
      [:div.ds-detail-box
       [detail-artifacts-block item proj]
       [detail-comments-block item draft on-update-draft
        on-jump-examples on-jump-evaluator]]]]))

(defn- dataset-identity-cell
  [item]
  [:td
   [:div.ds-name (:name item)]
   [:div.mono.ds-sub-text (:id item)]
   [:div.ds-sub-text (:task_schema item)]
   [:div.ds-sub-text (or (:size_label item) (ds/format-int (:n_rows item)))]])

(defn- dataset-action-cell
  [item expanded? on-toggle-expand]
  [:td
   [:div.ds-action-col
    [:span.badge (str (count (:comments item)) " cmt")]
    [:button.btn {:on-click (fn [e]
                              (.stopPropagation e)
                              (on-toggle-expand (:id item)))}
     (if expanded? "Hide" "Details")]]])

(defn- dataset-row
  [{:keys [item proj-mode expanded? draft on-toggle-expand
           on-update-draft on-jump-examples on-jump-evaluator]}]
  (let [sinfo (ds/status-info (:status item))]
    [:<>
     [:tr {:class (when expanded? "row-selected")
           :on-click #(on-toggle-expand (:id item))}
      [dataset-identity-cell item]
      [:td
       [:div.ds-status-col
        [:span.badge {:class (:cls sinfo)} (:short sinfo)]
        [:span.badge (ds/human-label (:modality item))]
        [:span.ds-sub-text (ds/human-label (:domain item))]]]
      [:td [sources-cell item]]
      [:td [embeddings-cell item]]
      [:td [projection-cell item proj-mode]]
      [dataset-action-cell item expanded? on-toggle-expand]]
     (when expanded?
       [expanded-detail-row item proj-mode draft
        on-update-draft on-jump-examples on-jump-evaluator])]))

(defn- catalog-comments-section
  [comments]
  (when (seq comments)
    [:details.raw-json-details
     [:summary (str "Catalog-Level Notes & Comments (" (count comments) ")")]
     (into [:div.comment-list {:style {:margin-top "0.5rem"}}]
           (map comment-card comments))]))

(defn- table-row-for
  [{:keys [proj-mode expanded-ids comment-drafts on-toggle-expand
           on-update-draft on-jump-examples on-jump-evaluator]} item]
  ^{:key (:id item)}
  [dataset-row
   {:item item :proj-mode proj-mode
    :expanded? (contains? expanded-ids (:id item))
    :draft (get comment-drafts (:id item))
    :on-toggle-expand on-toggle-expand
    :on-update-draft on-update-draft
    :on-jump-examples on-jump-examples
    :on-jump-evaluator on-jump-evaluator}])

(defn- empty-table-row
  [on-reset-filters]
  [:tr.empty-state-row
   [:td {:col-span 6}
    [:div.empty-state-inner
     [:span.ds-sub-text "No datasets match the active filters."]
     (when on-reset-filters
       [:button.btn {:type "button" :on-click on-reset-filters}
        "Reset filters"])]]])

(defn- dataset-table-card
  [visible {:keys [proj-mode on-reset-filters] :as props}]
  (let [proj-hdr (if (= proj-mode :sample_10k)
                   "Embed Time (10k)" "Embed Time (Full)")]
    [:section.panel-card {:aria-label "Datasets and Embeddings Table"}
     [:div.ds-table-wrap
      [:table.ds-table
       [:thead
        [:tr [:th "Dataset / Schema"] [:th "Status / Mod / Dom"]
         [:th "Where It Lives"] [:th "Linked Embeddings"]
         [:th proj-hdr] [:th "Notes"]]]
       (if (seq visible)
         (into [:tbody] (map #(table-row-for props %) visible))
         [:tbody [empty-table-row on-reset-filters]])]]]))

(defn datasets-studio
  "Main view for Tab 4: Datasets & Embeddings catalog."
  [{:keys [catalog filters sort-key proj-mode on-update-filter
           on-set-sort on-set-proj-mode on-reset-filters] :as props}]
  (let [datasets (or (:datasets catalog) [])
        visible (-> datasets
                    (ds/filter-datasets filters)
                    (ds/sort-datasets sort-key proj-mode))]
    [:div.replay-studio
     (when-not catalog
       [:section.panel-card
        [:div.ds-sub-text "Loading datasets_catalog.json..."]])
     [kpi-strip (ds/catalog-kpis datasets)]
     [baselines-bar catalog proj-mode on-set-proj-mode]
     [filter-bar {:datasets datasets :filters filters :sort-key sort-key
                  :shown-count (count visible) :on-update-filter on-update-filter
                  :on-set-sort on-set-sort :on-reset-filters on-reset-filters}]
     [dataset-table-card visible props]
     [catalog-comments-section (:comments catalog)]]))
