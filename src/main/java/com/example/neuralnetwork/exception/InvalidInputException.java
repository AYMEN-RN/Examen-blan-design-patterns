package com.example.neuralnetwork.exception;

/**
 * Levee lorsqu'une entree fournie au reseau est invalide
 * (null, mauvaise dimension, valeur non finie, ...).
 */
public class InvalidInputException extends NeuralNetworkException {

    public InvalidInputException(String message) {
        super(message);
    }
}
