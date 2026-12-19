(ns audit.examples-panel
  "Tab 5: Dataset Examples gallery with provenance badges, safe text previews,
   HF viewer fallback links, breadcrumb stepper, and stale-selection safety."
  (:require [audit.datasets-state :as ds]
            [audit.nav-select :as nav]
            [reagent.core :as r]))

(defonce ^:private failed-img-urls (r/atom #{}))

(defn- mark-img-failed!
  [url]
  (when url
    (swap! failed-img-urls conj url)))

(defn- meta-entries
  [meta-map]
  (->> meta-map
       (remove (fn [[k v]] (or (nil? v) (= v "")
                               (contains? #{:hf_viewer_url :image_note} k))))
       (map (fn [[k v]] [(name k) (if (coll? v) (pr-str v) (str v))]))))

(defn- hf-viewer-box
  [viewer-url note]
  [:div.hf-preview-box
   [:a.ds-link.hf-preview-link
    {:href viewer-url :target "_blank" :rel "noreferrer"}
    "Preview image on Hugging Face ->"]
   (when (seq note)
     [:span.ds-sub-text note])])

(defn- image-area
  [{:keys [image_url image_redacted id meta]}]
  (let [viewer-url (:hf_viewer_url meta)]
    (cond
      image_redacted
      [:div.redacted-box
       [:span.redacted-title "Image redacted — NSFW/safety content"]
       [:span.ds-sub-text "Metadata and labels shown safely without media."]]
      (and (seq image_url) (not (contains? @failed-img-urls image_url)))
      [:div.example-thumb-wrap
       [:img.example-thumb {:src image_url :alt (str "Example preview " id)
                            :loading "lazy" :referrer-policy "no-referrer"
                            :on-error #(mark-img-failed! image_url)}]]
      (seq image_url)
      [:div.redacted-box.example-thumb-fallback
       [:span.ds-sub-text "Image unavailable (blocked or expired URL)"]]
      (seq viewer-url)
      [hf-viewer-box viewer-url (:image_note meta)]
      :else nil)))

(defn- label-chips
  [labels]
  (when (seq labels)
    [:div.example-labels
     (for [[idx lbl] (map-indexed vector labels)]
       ^{:key idx}
       [:span.badge (if (string? lbl) lbl (str lbl))])]))

(defn- example-meta-footer
  [meta-map]
  (let [entries (meta-entries meta-map)]
    (when (seq entries)
      [:div.example-meta
       (for [[k v] entries]
         ^{:key k}
         [:span.mono.example-meta-item (str k "=" v)])])))

(defn- example-card
  [ex]
  (let [src-info (ds/example-source-info (:source ex))]
    ^{:key (or (:id ex) (:text ex))}
    [:article.example-card
     [:div.example-card-head
      [:span.badge {:class (:cls src-info)} (:label src-info)]
      (when (:modality ex)
        [:span.badge (ds/human-label (:modality ex))])]
     [image-area ex]
     [label-chips (:labels ex)]
     (when (seq (:text ex))
       [:p.example-text (:text ex)])
     [example-meta-footer (:meta ex)]]))

(defn- dataset-section-actions
  [ds-id on-view-catalog on-jump-evaluator]
  [:div.header-meta
   (when (and on-jump-evaluator (ds/evaluator-dataset? ds-id))
     [:button.btn {:type "button" :on-click #(on-jump-evaluator ds-id)}
      "Open in Evaluator"])
   [:button.btn {:type "button" :on-click #(on-view-catalog ds-id)}
    "View in Catalog"]])

(defn- dataset-section
  [item examples on-view-catalog on-jump-evaluator]
  (let [sinfo (ds/status-info (:status item))]
    ^{:key (:id item)}
    [:section.panel-card {:aria-label (str (:name item) " examples")}
     [:div.panel-header
      [:div.example-sec-head
       [:h2.panel-title (:name item)]
       [:span.mono.ds-sub-text (:id item)]
       [:span.badge {:class (:cls sinfo)} (:short sinfo)]
       [:span.badge (ds/human-label (:modality item))]
       [:span.badge (str (count examples) " ex")]]
      [dataset-section-actions (:id item) on-view-catalog on-jump-evaluator]]
     [:div.example-grid
      (map example-card (take 4 examples))]]))

(defn- subnav-breadcrumb
  [focused on-select-dataset]
  [:div.breadcrumb
   [:button.breadcrumb-link {:type "button"
                             :on-click #(on-select-dataset nil)}
    "Catalog / Examples"]
   (when focused
     [:<>
      [:span.breadcrumb-sep "/"]
      [:span.ds-strong (:name focused)]
      [:span.mono.ds-sub-text (str "(" (:id focused) ")")]])])

(defn- subnav-actions
  [focused ids on-select-dataset on-view-catalog on-jump-evaluator]
  (let [step (when focused (ds/prev-next-id ids (:id focused)))]
    [:div.header-meta
     (if focused
       [:<>
        [:button.btn {:type "button" :disabled (nil? (:prev step))
                      :on-click #(on-select-dataset (:prev step))} "< Prev"]
        [:button.btn {:type "button" :disabled (nil? (:next step))
                      :on-click #(on-select-dataset (:next step))} "Next >"]
        (when (and on-jump-evaluator (ds/evaluator-dataset? (:id focused)))
          [:button.btn {:type "button"
                        :on-click #(on-jump-evaluator (:id focused))}
           "Open in Evaluator"])
        [:button.btn {:type "button" :on-click #(on-view-catalog (:id focused))}
         "View in Catalog"]]
       (when-let [first-id (first ids)]
         [:button.btn {:type "button" :on-click #(on-select-dataset first-id)}
          "Focus first dataset"]))]))

(defn- subnav-bar
  [{:keys [focused matching on-select-dataset on-view-catalog
           on-jump-evaluator]}]
  [:div.subnav-bar {:role "region" :aria-label "Examples navigation"}
   [subnav-breadcrumb focused on-select-dataset]
   [subnav-actions focused (mapv :id matching) on-select-dataset
    on-view-catalog on-jump-evaluator]])

(defn- dataset-picker-control
  [matching examples-by-ds selected-id on-select-dataset]
  (let [opts (into [[nil (str "All Matching (" (count matching)
                              ") — or pick 1 to focus")]]
                   (map (fn [item]
                          (let [cnt (count (ds/examples-for-dataset
                                            examples-by-ds (:id item)))]
                            [(:id item) (str (:name item) " (" cnt " ex)")]))
                        matching))]
    [nav/adaptive-choice
     {:id "examples-dataset-select"
      :label "Dataset"
      :aria-label "Choose dataset examples to focus"
      :hint "Filters above narrow this list"
      :always-select? true
      :unlisted-label #(str "Filtered out: " %)
      :options opts
      :value selected-id
      :on-change on-select-dataset}]))

(defn- examples-modality-options
  [datasets]
  (into [["all" "All Modalities"]]
        (map #(vector % (ds/human-label %))
             (ds/unique-field-values datasets :modality))))

(defn- examples-filter-selects
  [datasets filters on-update-filter]
  [:<>
   [nav/adaptive-choice
    {:id "examples-status-filter" :label "Status"
     :aria-label "Filter example datasets by status"
     :options (ds/status-options-with-counts datasets)
     :value (:status filters) :always-select? true
     :on-change #(on-update-filter :status %)}]
   [nav/adaptive-choice
    {:id "examples-modality-filter" :label "Modality"
     :aria-label "Filter example datasets by modality"
     :options (examples-modality-options datasets)
     :value (:modality filters) :always-select? true
     :on-change #(on-update-filter :modality %)}]])

(defn- examples-controls-row
  [{:keys [datasets matching ex-map filters selected-id
           on-update-filter on-select-dataset on-reset-filters]}]
  [:div.filter-controls-row
   [examples-filter-selects datasets filters on-update-filter]
   [:div.choice-field
    [:label.choice-label {:for "examples-search-input"} "Search"]
    [:input#examples-search-input.filter-input
     {:type "search" :aria-label "Search example datasets"
      :placeholder "name, id, alias..."
      :value (:query filters)
      :on-change #(on-update-filter :query (.. % -target -value))}]]
   (when (ds/filters-active? filters)
     [:button.btn {:type "button" :on-click on-reset-filters} "Reset filters"])
   [dataset-picker-control matching ex-map selected-id on-select-dataset]
   (when selected-id
     [:button.btn {:type "button" :on-click #(on-select-dataset nil)}
      "Clear focus"])])

(defn- stale-selection-banner
  [selected-id on-select-dataset on-reset-filters]
  [:div.stale-banner {:role "status"}
   [:span.ds-sub-text
    (str "Focused dataset \"" selected-id "\" is hidden by active filters.")]
   [:div.header-meta
    [:button.btn {:type "button" :on-click #(on-select-dataset nil)}
     "Show matching"]
    [:button.btn {:type "button" :on-click on-reset-filters}
     "Reset filters"]]])

(defn- examples-filter-bar
  [{:keys [datasets matching stale? selected-id on-select-dataset
           on-reset-filters] :as ctx}]
  [:section.panel-card {:aria-label "Examples Filters"}
   [:div.filter-bar-head
    [:span.choice-label "Filters"]
    [:span.ds-sub-text
     (str "Showing " (count matching) " of " (count datasets)
          " datasets with previews · Evaluator covers 6 trained")]]
   [examples-controls-row ctx]
   (when stale?
     [stale-selection-banner selected-id on-select-dataset on-reset-filters])])

(defn- examples-sections
  [shown ex-map on-view-catalog on-jump-evaluator on-reset-filters]
  (if (seq shown)
    [:<>
     (for [item shown
           :let [exs (ds/examples-for-dataset ex-map (:id item))]]
       [dataset-section item exs on-view-catalog on-jump-evaluator])]
    [:section.panel-card
     [:div.empty-state-inner
      [:span.ds-sub-text "No datasets match the active filters."]
      (when on-reset-filters
        [:button.btn {:type "button" :on-click on-reset-filters}
         "Reset filters"])]]))

(defn examples-studio
  "Main view for Tab 5: Dataset Examples gallery."
  [{:keys [catalog examples-data filters selected-id on-view-catalog
           on-jump-evaluator on-reset-filters] :as props}]
  (let [datasets (or (:datasets catalog) [])
        ex-map (or (:examples_by_dataset examples-data) {})
        matching (ds/filter-examples-datasets datasets ex-map filters)
        {:keys [shown stale? focused]} (ds/resolve-examples-shown
                                        matching selected-id)]
    [:div.replay-studio
     (when-not examples-data
       [:section.panel-card
        [:div.ds-sub-text "Loading dataset_examples.json..."]])
     [subnav-bar (assoc props :focused focused :matching matching)]
     [examples-filter-bar (assoc props :datasets datasets :matching matching
                                 :ex-map ex-map :stale? stale?)]
     [examples-sections shown ex-map on-view-catalog
      on-jump-evaluator on-reset-filters]]))
