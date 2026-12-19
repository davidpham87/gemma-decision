(ns audit.examples-panel
  "Tab 5: Dataset Examples gallery with provenance badges, safe text previews,
   and redacted/lazy-loading image handling."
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
       (remove (fn [[_ v]] (or (nil? v) (= v ""))))
       (map (fn [[k v]] [(name k) (if (coll? v) (pr-str v) (str v))]))))

(defn- image-area
  [{:keys [image_url image_redacted id]}]
  (cond
    image_redacted
    [:div.redacted-box
     [:span.redacted-title "Image redacted — NSFW/safety content"]
     [:span.ds-sub-text "Metadata and labels shown safely without media."]]
    (and (seq image_url) (not (contains? @failed-img-urls image_url)))
    [:div.example-thumb-wrap
     [:img.example-thumb
      {:src image_url :alt (str "Example preview " id)
       :loading "lazy" :referrer-policy "no-referrer"
       :on-error #(mark-img-failed! image_url)}]]
    (seq image_url)
    [:div.redacted-box.example-thumb-fallback
     [:span.ds-sub-text "Image unavailable (blocked or expired URL)"]]
    :else nil))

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

(defn- dataset-section
  [item examples on-view-catalog]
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
      [:button.btn {:on-click #(on-view-catalog (:id item))}
       "View in Catalog"]]
     [:div.example-grid
      (map example-card (take 4 examples))]]))

(defn- dataset-picker-control
  [matching examples-by-ds selected-id on-select-dataset]
  (let [opts (into [[nil (str "All Matching (" (count matching) ")")]]
                   (map (fn [item]
                          (let [cnt (count (ds/examples-for-dataset
                                            examples-by-ds (:id item)))]
                            [(:id item) (str (:name item) " (" cnt ")")]))
                        matching))]
    [nav/adaptive-choice
     {:id "examples-dataset-select"
      :label "Dataset"
      :aria-label "Choose dataset examples to view"
      :options opts
      :value selected-id
      :on-change on-select-dataset}]))

(defn- modality-select
  [datasets active-mod on-change]
  (let [mods (into [["all" "All Modalities"]]
                   (map #(vector % (ds/human-label %))
                        (ds/unique-field-values datasets :modality)))]
    [:select.filter-select
     {:aria-label "Modality" :value active-mod
      :on-change #(on-change (.. % -target -value))}
     (for [[v lbl] mods] ^{:key v} [:option {:value v} lbl])]))

(defn- examples-controls-row
  [datasets matching examples-by-ds filters selected-id
   on-update-filter on-select-dataset]
  [:div.filter-controls-row
   [nav/adaptive-choice
    {:id "examples-status-filter" :label "Status"
     :aria-label "Filter example datasets by status"
     :options ds/status-filter-chips :value (:status filters)
     :on-change #(on-update-filter :status %)}]
   [modality-select datasets (:modality filters)
    #(on-update-filter :modality %)]
   [dataset-picker-control matching examples-by-ds selected-id
    on-select-dataset]
   [:input.filter-input
    {:type "search" :placeholder "Search datasets..."
     :value (:query filters)
     :on-change #(on-update-filter :query (.. % -target -value))}]
   (when selected-id
     [:button.btn {:on-click #(on-select-dataset nil)} "Clear focus"])])

(defn- examples-filter-bar
  [datasets matching examples-by-ds filters selected-id
   on-update-filter on-select-dataset]
  [:section.panel-card {:aria-label "Examples Filters"}
   [examples-controls-row datasets matching examples-by-ds filters selected-id
    on-update-filter on-select-dataset]])

(defn- examples-sections
  [shown ex-map on-view-catalog]
  (if (seq shown)
    [:<>
     (for [item shown
           :let [exs (ds/examples-for-dataset ex-map (:id item))]]
       [dataset-section item exs on-view-catalog])]
    [:section.panel-card
     [:div.ds-sub-text "No datasets match the active filters."]]))

(defn examples-studio
  "Main view for Tab 5: Dataset Examples gallery."
  [{:keys [catalog examples-data filters selected-id
           on-update-filter on-select-dataset on-view-catalog]}]
  (let [datasets (or (:datasets catalog) [])
        ex-map (or (:examples_by_dataset examples-data) {})
        matching (ds/filter-examples-datasets datasets ex-map filters)
        shown (if selected-id
                (filter #(= (:id %) selected-id) datasets)
                matching)]
    [:div.replay-studio
     (when-not examples-data
       [:section.panel-card
        [:div.ds-sub-text
         "Loading dataset_examples.json (or not generated yet)..."]])
     [examples-filter-bar datasets matching ex-map filters selected-id
      on-update-filter on-select-dataset]
     [examples-sections shown ex-map on-view-catalog]]))
