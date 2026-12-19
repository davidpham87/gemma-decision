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
    (is (= "6 views" (nav/format-choice-summary nav/primary-nav-groups "view")))))
