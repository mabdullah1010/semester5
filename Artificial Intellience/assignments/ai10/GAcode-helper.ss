;***************************** evaluate-ind **************************
; Evaluates and returns the fitness of the input individual.  
; Returns the fitness of the ind

(define GAevaluate-ind 
  (lambda (ind)


(define int-target-list '(10 25 42 7 99))

;; 1. Learn to have all integers as large as possible
(define GAevaluate-largest
  (lambda (ind)
    (apply + ind)))

;; 2. Learn to have all integers equally divisible by 10 (mod 10 = 0)
(define GAevaluate-div10
  (lambda (ind)
    (apply +
      (map (lambda (x)
             (let ((r (modulo x 10)))
               (- 10 (min r (- 10 r)))))
           ind))))

;; 3. Learn any specified set of integers in int-target-list
(define GAevaluate-target
  (lambda (ind)
    (let ((total-error
           (apply +
             (map (lambda (x target) (abs (- x target)))
                  ind
                  int-target-list))))
      (/ 1000.0 (+ 1 total-error)))))

;; Active evaluation function used by the GA (change this line to switch tests)
(define GAevaluate-ind GAevaluate-largest)
; (define GAevaluate-ind GAevaluate-div10)
; (define GAevaluate-ind GAevaluate-target)
       