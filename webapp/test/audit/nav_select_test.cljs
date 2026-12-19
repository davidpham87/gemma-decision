(ns audit.nav-select-test
  "Tests for adaptive <=5 buttons / >5 select navigation helpers."
  (:require [audit.nav-select :as nav]
            [cljs.test :refer [deftest is testing]]))

(defn- make-opts
  [n]
  (mapv (fn [i] [(keyword (str "k" i)) (str "Option " i)]) (range n)))

(deftest threshold-boundary-test
  (testing "uses buttons for <= 5 choices and select for > 5 choices"
    (doseq [n (range 0 6)]
      (is (false? (nav/use-select? (make-opts n))) (str "n=" n)))
    (doseq [n [6 7 12 66]]
      (is (true? (nav/use-select? (make-opts n))) (str "n=" n)))))

(deftest grouped-options-test
  (testing "primary-nav-groups has 6 unique views and triggers select mode"
    (let [flat (nav/flatten-options nav/primary-nav-groups)
          keys-only (mapv first flat)]
      (is (true? (nav/grouped? nav/primary-nav-groups)))
      (is (= 6 (count flat)))
      (is (= 6 (count (set keys-only))))
      (is (= #{:datasets :audit :policy :ga :catalog :examples}
             (set keys-only)))
      (is (true? (nav/use-select? nav/primary-nav-groups))))))

(deftest lossless-value-roundtrip-test
  (testing "encode-value and value-lookup preserve nil, kw, int, and string"
    (let [opts [[nil "All"]
                [:trained-embedded "Trained"]
                ["ready-image-text" "Ready"]
                [50 "iter 50"]
                ["100" "str 100"]]
          lut (nav/value-lookup opts)]
      (doseq [[orig _] opts]
        (is (= orig (get lut (nav/encode-value orig)))))
      (is (not= (nav/encode-value 50) (nav/encode-value "50")))
      (is (not= (nav/encode-value :all) (nav/encode-value "all"))))))

(deftest flat-options-passthrough-test
  (testing "flat option vectors flatten identically"
    (let [opts [["a" "Alpha"] ["b" "Beta"]]]
      (is (false? (nav/grouped? opts)))
      (is (= opts (nav/flatten-options opts))))))

(deftest format-choice-summary-test
  (testing "pluralizes option summaries cleanly"
    (is (= "1 view" (nav/format-choice-summary [[:a "A"]] "view")))
    (is (= "6 views"
           (nav/format-choice-summary nav/primary-nav-groups "view")))))

(deftest always-select-override-test
  (testing "always-select? forces select mode even when option count <= 5"
    (is (false? (nav/use-select? (make-opts 2))))
    (is (true? (nav/use-select? (make-opts 2) true)))
    (is (true? (nav/use-select? (make-opts 0) true)))))

(deftest resolve-unlisted-label-test
  (testing "resolves string, function, and default unlisted option labels"
    (is (= "Custom" (nav/resolve-unlisted-label "Custom" 38)))
    (is (= "Current (v38, rejected)"
           (nav/resolve-unlisted-label #(str "Current (v" % ", rejected)") 38)))
    (is (= "Unlisted (foo)" (nav/resolve-unlisted-label nil :foo)))
    (is (= "Select..." (nav/resolve-unlisted-label nil nil)))))

(deftest nav-groups-with-counts-test
  (testing "default groups carry (65) and dynamic overrides update counts"
    (let [flat-default (into {} (nav/flatten-options nav/primary-nav-groups))
          flat-custom (into {} (nav/flatten-options
                                (nav/nav-groups-with-counts
                                 {:eval-count 8 :catalog-count 70})))]
      (is (= "Datasets & Embeddings (65)" (:catalog flat-default)))
      (is (= "Dataset Examples (65)" (:examples flat-default)))
      (is (= "Dataset Evaluator (8)" (:datasets flat-custom)))
      (is (= "Datasets & Embeddings (70)" (:catalog flat-custom)))
      (is (= "Dataset Examples (70)" (:examples flat-custom))))))
