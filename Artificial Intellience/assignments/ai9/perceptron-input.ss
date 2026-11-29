;; Training sets for Part 1 & Part 2
(define training-input
  '(((1 0) 1)
    ((0 0) 0)
    ((0 1) 1)
    ((1 1) 1)))

(define training-or training-input)

(define training-and
  '(((1 0) 0)
    ((0 0) 0)
    ((0 1) 0)
    ((1 1) 1)))

(define training-xor
  '(((1 0) 1)
    ((0 0) 0)
    ((0 1) 1)
    ((1 1) 0)))

;; Training set for Part 3: passable when stability > 0.9 AND height < 0.5
(define training-passable
  '(((0.95 0.10) 1)
    ((0.99 0.20) 1)
    ((0.92 0.35) 1)
    ((0.96 0.45) 1)
    ((0.91 0.48) 1)
    ((0.89 0.48) 0)
    ((0.85 0.20) 0)
    ((0.70 0.10) 0)
    ((0.50 0.30) 0)
    ((0.95 0.52) 0)
    ((0.98 0.60) 0)
    ((0.99 0.85) 0)
    ((0.30 0.90) 0)))

;; Helper functions to print outputs automatically
(define test-set
  (lambda (lst)
    (if (null? lst)
        (newline)
        (let* ((pair (car lst))
               (in (car pair))
               (target (cadr pair)))
          (display "  input=")
          (display in)
          (display " target=")
          (display target)
          (display " -> output=")
          (display (perceptron in))
          (newline)
          (test-set (cdr lst))))))

(define run-experiment
  (lambda (label data steps num-inputs)
    (display "=== ")
    (display label)
    (display " (epsilon=")
    (display epsilon)
    (display ", steps=")
    (display steps)
    (display ") ===")
    (newline)
    (display "Final threshold-weights: ")
    (display (do-learning-random data steps num-inputs))
    (newline)
    (test-set data)))

;; ==========================================
;; Automatic execution on load
;; ==========================================

;; Part 1: OR, AND, and XOR over 1000 generations (epsilon = 1)
(set! epsilon 1)
(run-experiment "PART 1: OR" training-or 1000 2)
(run-experiment "PART 1: AND" training-and 1000 2)
(run-experiment "PART 1: XOR" training-xor 1000 2)

;; Part 2: OR with epsilon = 10, 100, 1000
(set! epsilon 10)
(run-experiment "PART 2: OR" training-or 1000 2)

(set! epsilon 100)
(run-experiment "PART 2: OR" training-or 1000 2)

(set! epsilon 1000)
(run-experiment "PART 2: OR" training-or 1000 2)

;; Part 3: Continuous passability (stability > 0.9 and height < 0.5)
(set! epsilon 5)
(run-experiment "PART 3: PASSABILITY" training-passable 10000 2)

;; Reset epsilon to default
(set! epsilon 1)