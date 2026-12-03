; AI 10
; Muhammad Abdullah
; December 3rd 2026

;***************************** evaluate-ind **************************
; Evaluates and returns the fitness of the input individual.  
; Returns the fitness of the ind

(define int-target-list '(10 25 42 7 99 150 200 64))

; have all integers as large as possible (max is 255) or 2^8 -1

(define GAevaluate-largest
  (lambda (ind)
    (let ((s (apply + ind)))

      (* s s s s))))

; have all integers equally divisible by 10 (mod 10 = 0)
(define GAevaluate-div10
  (lambda (ind)
    (apply +

      (map (lambda (x)
             (let ((r (modulo x 10)))
               (if (= r 0)
                 50
               ;else
                 (- 10 (min r (- 10 r))))))
           ind))))

; sum of absolute differences from int-target-list

(define GAtarget-error
  (lambda (ind targets)

    (if (or (null? ind) (null? targets))
      0

    ;else
      (+ (abs (- (car ind) (car targets)))

         (GAtarget-error (cdr ind) (cdr targets))))))

; any set of integers specified in int-target-list

(define GAevaluate-target
  (lambda (ind)

    (let ((denom (+ 1 (GAtarget-error ind int-target-list))))
      (/ 10000.0 (* denom denom)))))


(define GAevaluate-ind GAevaluate-largest)