package com.example.neuralnetwork.security;

import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * {@link SecurityContext} : immuabilite, roles, cas limites de construction.
 */
class SecurityContextTest {

    @Test
    void storesUsernameAndRoles() {
        SecurityContext context = new SecurityContext("alice", List.of("ADMIN", "USER"));

        assertEquals("alice", context.username());
        assertEquals(Set.of("ADMIN", "USER"), context.roles());
    }

    @Test
    void rolesAreUnmodifiable() {
        SecurityContext context = new SecurityContext("alice", List.of("ADMIN"));

        assertThrows(UnsupportedOperationException.class, () -> context.roles().add("SUPER_ADMIN"));
    }

    @Test
    void hasRoleIsCaseSensitiveAndNullSafe() {
        SecurityContext context = new SecurityContext("alice", List.of("ADMIN"));

        assertTrue(context.hasRole("ADMIN"));
        assertFalse(context.hasRole("admin"));
        assertFalse(context.hasRole(null));
    }

    @Test
    void hasAnyRoleMatchesAtLeastOne() {
        SecurityContext context = new SecurityContext("alice", List.of("USER"));

        assertTrue(context.hasAnyRole("ADMIN", "USER"));
        assertFalse(context.hasAnyRole("ADMIN", "DATA_SCIENTIST"));
        assertFalse(context.hasAnyRole());
    }

    @Test
    void allowsAuthenticatedUserWithoutRoles() {
        SecurityContext context = new SecurityContext("bob", List.of());

        assertTrue(context.roles().isEmpty());
        assertFalse(context.hasAnyRole("ADMIN"));
    }

    @Test
    void rejectsInvalidUsernameOrRoles() {
        assertThrows(NullPointerException.class, () -> new SecurityContext(null, List.of("ADMIN")));
        assertThrows(IllegalArgumentException.class, () -> new SecurityContext(" ", List.of("ADMIN")));
        assertThrows(NullPointerException.class, () -> new SecurityContext("alice", null));
        assertThrows(IllegalArgumentException.class,
                () -> new SecurityContext("alice", Arrays.asList("ADMIN", " ")));
        assertThrows(NullPointerException.class,
                () -> new SecurityContext("alice", Arrays.asList("ADMIN", null)));
    }
}
